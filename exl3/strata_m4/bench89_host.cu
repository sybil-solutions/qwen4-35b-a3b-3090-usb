// Opt89 timing host (card must be free): per case, the layer's resident experts as (1) one grouped reconstruct of every gate and up
// matrix + one of every down matrix (exllamav3 reconstruct_had_tile, 3 bpw MUL1) into fp16 scratch, (2) one grouped fp16 GEMM for
// gate and up (K 2560, N 640) and one for down (K 640, N 2560, fp32 out). Weights/activations are constant fills: the trellis decode
// and the MMA cost do not depend on the values. Prints one JSON line per case. Compare with chain86/88's exl3s_prefill_moe times.
// Usage: bench89 E:rows[,E:rows...] ... (e.g. 178:94 = 178 experts of 94 rows; 178:skew = bench86's lognormal skew, 16,800 rows).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
extern "C" __global__ void b89_recon_k3(half* const*, const uint16_t* const*, const half* const*, const half* const*, int) {}
extern "C" __global__ void b89_ggemm_f16(int, int, const int*, const __half* const*, const __half* const*, __half* const*) {}
extern "C" __global__ void b89_ggemm_f32(int, int, const int*, const __half* const*, const __half* const*, float* const*) {}

static constexpr int H = 2560, F = 640;
static constexpr size_t PK = (size_t) H * F * 3 / 8;   // packed bytes per 2560 x 640 matrix at 3 bpw

template <typename T> static T* dev(size_t n) { T* p = nullptr; return cudaMalloc(&p, n * sizeof(T)) == cudaSuccess ? p : nullptr; }
template <typename T> static T* table(const std::vector<T>& v) { T* p = dev<T>(v.size()); cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); return p; }

int main(int argc, char** argv) {
    cudaStream_t s; cudaStreamCreate(&s);
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 20;
    for (int a = 1; a < argc; a++) {
        const std::string spec = argv[a];
        const int E = atoi(spec.c_str());
        const std::string rs = spec.substr(spec.find(':') + 1);
        std::vector<int> cnt(E);
        if (rs == "skew") {   // lognormal sigma 0.8 scaled to 16,800 rows (bench86's 33K_skew_178)
            std::mt19937 g(86); std::lognormal_distribution<double> d(0.0, 0.8); std::vector<double> w(E); double t = 0;
            for (auto& x : w) t += (x = d(g));
            int sum = 0; for (int e = 0; e < E; e++) sum += (cnt[e] = std::max(1, (int) std::lround(w[e] / t * 16800)));
        } else for (auto& c : cnt) c = atoi(rs.c_str());
        int rows = 0, maxr = 0; for (int c : cnt) { rows += c; maxr = std::max(maxr, c); }
        uint16_t* packed = dev<uint16_t>(E * 3 * PK / 2);
        half* sc = dev<half>(2 * (size_t) E * 3 * H);            // suh / svh per matrix (2560 + 640 used; 2560 each allocated)
        half* W = dev<half>((size_t) E * 3 * H * F);
        half* X = dev<half>((size_t) rows * H);
        half* G = dev<half>((size_t) rows * F);
        half* U = dev<half>((size_t) rows * F);
        float* O = dev<float>((size_t) rows * H);
        if (!packed || !sc || !W || !X || !G || !U || !O) { printf("{\"case\": \"%s\", \"error\": \"alloc\"}\n", argv[a]); return 3; }
        cudaMemset(packed, 0x5a, E * 3 * PK); cudaMemset(sc, 0x3c, 2 * (size_t) E * 3 * H * 2); cudaMemset(X, 0x1c, (size_t) rows * H * 2);
        cudaMemset(G, 0x1c, (size_t) rows * F * 2);
        // matrices: [0, E) gate, [E, 2E) up, [2E, 3E) down; each W slot H * F halves
        std::vector<half*> wo(3 * E); std::vector<const uint16_t*> pk(3 * E); std::vector<const half*> su(3 * E), sv(3 * E);
        for (int m = 0; m < 3 * E; m++) {
            wo[m] = W + (size_t) m * H * F; pk[m] = packed + m * PK / 2;
            su[m] = sc + (size_t) 2 * m * H; sv[m] = sc + (size_t) (2 * m + 1) * H;
        }
        std::vector<const __half*> a1(2 * E), b1(2 * E), a2(E), b2(E); std::vector<__half*> c1(2 * E); std::vector<float*> c2(E);
        std::vector<int> m1(2 * E), m2(E);
        for (int e = 0, off = 0; e < E; off += cnt[e], e++) {
            a1[e] = a1[E + e] = X + (size_t) off * H; b1[e] = wo[e]; b1[E + e] = wo[E + e];
            c1[e] = G + (size_t) off * F; c1[E + e] = U + (size_t) off * F; m1[e] = m1[E + e] = cnt[e];
            a2[e] = G + (size_t) off * F; b2[e] = wo[2 * E + e]; c2[e] = O + (size_t) off * H; m2[e] = cnt[e];
        }
        auto t_wo = table(wo); auto t_pk = table(pk); auto t_su = table(su); auto t_sv = table(sv);
        auto t_a1 = table(a1), t_b1 = table(b1), t_a2 = table(a2), t_b2 = table(b2); auto t_c1 = table(c1); auto t_c2 = table(c2);
        auto t_m1 = table(m1), t_m2 = table(m2);
        const unsigned mt = (unsigned) (maxr + 127) / 128;
        auto recon_gu = [&] { b89_recon_k3<<<dim3(F / 128, H / 128, 2 * E), 256, 0, s>>>(t_wo, t_pk, t_su, t_sv, F / 16); };
        auto recon_d = [&] { b89_recon_k3<<<dim3(H / 128, F / 128, E), 256, 0, s>>>(t_wo + 2 * E, t_pk + 2 * E, t_su + 2 * E, t_sv + 2 * E, H / 16); };
        auto gemm1 = [&] { b89_ggemm_f16<<<dim3(mt, F / 128, 2 * E), 256, 0, s>>>(F, H, t_m1, t_a1, t_b1, t_c1); };
        auto gemm2 = [&] { b89_ggemm_f32<<<dim3(mt, H / 128, E), 256, 0, s>>>(H, F, t_m2, t_a2, t_b2, t_c2); };
        auto timed = [&](auto&& f) {
            f(); if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) return -1.0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; r++) f();
            cudaStreamSynchronize(s);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        };
        const double r1 = timed(recon_gu), r2 = timed(recon_d), g1 = timed(gemm1), g2 = timed(gemm2);
        const double all = timed([&] { recon_gu(); recon_d(); gemm1(); gemm2(); });
        const double gf = 2.0 * rows * (2.0 * H * F + (double) F * H) / 1e9;
        printf("{\"case\": \"%s\", \"experts\": %d, \"rows\": %d, \"max_rows\": %d, \"recon_gu_ms\": %.3f, \"recon_d_ms\": %.3f, \"gemm_gu_ms\": %.3f, "
               "\"gemm_d_ms\": %.3f, \"total_ms\": %.3f, \"gemm_tflops\": %.1f, \"total_tflops\": %.1f}\n",
               argv[a], E, rows, maxr, r1, r2, g1, g2, all, gf / (g1 + g2), gf / all);
        fflush(stdout);
        for (void* p : std::initializer_list<void*>{packed, sc, W, X, G, U, O, t_wo, t_pk, t_su, t_sv, t_a1, t_b1, t_a2, t_b2, t_c1, t_c2, t_m1, t_m2}) cudaFree(p);
    }
    return 0;
}
