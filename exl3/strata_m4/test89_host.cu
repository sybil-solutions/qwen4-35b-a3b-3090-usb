// Opt89 correctness + timing on real blobs (card must be free): one case dir in test_exl3s_pf's format (meta.txt, slots.bin,
// xs.bin, dm0.bin, cnt.bin, off.bin). Runs the fused exl3s_prefill_moe (libstrata_exl3, LIB) and the Opt89 path (grouped
// reconstruct of every gate / up / down matrix -> grouped fp16 GEMM gate, up -> silu(gate) * up -> grouped GEMM down, fp32 rows
// at off[i]) on the same inputs; prints relative L2 error and max abs diff of Opt89 vs fused, the fused run-to-run diff, and times.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
extern "C" __global__ void b89_recon_k3(half* const*, const uint16_t* const*, const half* const*, const half* const*, int) {}
extern "C" __global__ void b89_ggemm_f16(int, int, const int*, const __half* const*, const __half* const*, __half* const*) {}
extern "C" __global__ void b89_ggemm_f32(int, int, const int*, const __half* const*, const __half* const*, float* const*) {}
extern "C" __global__ void b89_silu_mul(__half*, const __half*, long long) {}

static constexpr int H = 2560, F = 640;
static std::vector<char> slurp(const std::string& p) {
    std::vector<char> v; FILE* f = fopen(p.c_str(), "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); v.resize(ftell(f)); fseek(f, 0, SEEK_SET);
    if (fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); fclose(f); return v;
}
static void* up(const void* d, size_t n) { void* p = nullptr; cudaMalloc(&p, n); cudaMemcpy(p, d, n, cudaMemcpyHostToDevice); return p; }
template <typename T> static T* table(const std::vector<T>& v) { return (T*) up(v.data(), v.size() * sizeof(T)); }

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: test89 LIB DIR\n"); return 2; }
    const std::string dir = argv[2];
    void* lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    auto create = (void* (*)(int, int, const unsigned*, char*, int)) dlsym(lib, "exl3s_pf_create");
    auto run = (int (*)(void*, const uint16_t*, float*, int, const int32_t*, const int32_t*, const unsigned long long*,
                        int, const unsigned*, cudaStream_t)) dlsym(lib, "exl3s_prefill_moe");
    if (!create || !run) { fprintf(stderr, "missing symbols\n"); return 1; }
    int E, rows, reps; unsigned long long blob; unsigned o9[9]; int bits = 3;
    FILE* m = fopen((dir + "/meta.txt").c_str(), "r");
    if (!m || fscanf(m, "%d %d %llu %d", &E, &rows, &blob, &reps) != 4) return 3;
    for (int i = 0; i < 9; ++i) if (fscanf(m, "%u", &o9[i]) != 1) return 3;
    if (fscanf(m, "%d", &bits) != 1) bits = 3;
    fclose(m);
    if (bits != 3) { fprintf(stderr, "Opt89 covers 3-bit trellis only\n"); return 3; }
    auto slots = slurp(dir + "/slots.bin"), xs = slurp(dir + "/xs.bin"), cntb = slurp(dir + "/cnt.bin"), offb = slurp(dir + "/off.bin");
    if (slots.size() != (size_t) E * blob || xs.size() != (size_t) rows * H * 2) return 5;
    const int32_t* cnt = (const int32_t*) cntb.data(); const int32_t* off = (const int32_t*) offb.data();
    char err[256] = {};
    void* ctx = create(2048 * 10, 256, o9, err, sizeof err);
    if (!ctx) { fprintf(stderr, "%s\n", err); return 4; }
    char* dS = (char*) up(slots.data(), slots.size()); half* dX = (half*) up(xs.data(), xs.size());
    float *dF = nullptr, *dN = nullptr; cudaMalloc(&dF, (size_t) rows * H * 4); cudaMalloc(&dN, (size_t) rows * H * 4);
    cudaMemset(dF, 0, (size_t) rows * H * 4); cudaMemset(dN, 0, (size_t) rows * H * 4);
    half *W = nullptr, *G = nullptr, *U = nullptr;
    if (cudaMalloc(&W, (size_t) 3 * E * H * F * 2) || cudaMalloc(&G, (size_t) rows * F * 2) || cudaMalloc(&U, (size_t) rows * F * 2)) return 4;
    std::vector<unsigned long long> bp(E);
    for (int i = 0; i < E; ++i) bp[i] = (unsigned long long) dS + (unsigned long long) i * blob;
    cudaStream_t s; cudaStreamCreate(&s);
    // Opt89 tables: matrices [0, E) gate, [E, 2E) up, [2E, 3E) down
    std::vector<half*> wo(3 * E); std::vector<const uint16_t*> pk(3 * E); std::vector<const half*> su(3 * E), sv(3 * E);
    for (int w = 0; w < 3; ++w)
        for (int i = 0; i < E; ++i) {
            const char* b = dS + (size_t) i * blob;
            wo[w * E + i] = W + (size_t) (w * E + i) * H * F;
            pk[w * E + i] = (const uint16_t*) (b + o9[3 * w]); su[w * E + i] = (const half*) (b + o9[3 * w + 1]); sv[w * E + i] = (const half*) (b + o9[3 * w + 2]);
        }
    std::vector<const __half*> a1(2 * E), b1(2 * E), a2(E), b2(E); std::vector<__half*> c1(2 * E); std::vector<float*> c2(E);
    std::vector<int> m1(2 * E), m2(E); int maxr = 0;
    for (int i = 0; i < E; ++i) {
        a1[i] = a1[E + i] = dX + (size_t) off[i] * H; b1[i] = wo[i]; b1[E + i] = wo[E + i];
        c1[i] = G + (size_t) off[i] * F; c1[E + i] = U + (size_t) off[i] * F; m1[i] = m1[E + i] = cnt[i];
        a2[i] = G + (size_t) off[i] * F; b2[i] = wo[2 * E + i]; c2[i] = dN + (size_t) off[i] * H; m2[i] = cnt[i];
        maxr = std::max(maxr, (int) cnt[i]);
    }
    auto t_wo = table(wo); auto t_pk = table(pk); auto t_su = table(su); auto t_sv = table(sv);
    auto t_a1 = table(a1), t_b1 = table(b1), t_a2 = table(a2), t_b2 = table(b2); auto t_c1 = table(c1); auto t_c2 = table(c2);
    auto t_m1 = table(m1), t_m2 = table(m2);
    const unsigned mt = (unsigned) (maxr + 127) / 128;
    auto recon = [&] {
        b89_recon_k3<<<dim3(F / 128, H / 128, 2 * E), 256, 0, s>>>(t_wo, t_pk, t_su, t_sv, F / 16);
        b89_recon_k3<<<dim3(H / 128, F / 128, E), 256, 0, s>>>(t_wo + 2 * E, t_pk + 2 * E, t_su + 2 * E, t_sv + 2 * E, H / 16);
    };
    auto gemms = [&] {
        b89_ggemm_f16<<<dim3(mt, F / 128, 2 * E), 256, 0, s>>>(F, H, t_m1, t_a1, t_b1, t_c1);
        b89_silu_mul<<<dim3(1024), 256, 0, s>>>(G, U, (long long) rows * F);
        b89_ggemm_f32<<<dim3(mt, H / 128, E), 256, 0, s>>>(H, F, t_m2, t_a2, t_b2, t_c2);
    };
    auto fused = [&] { return run(ctx, (const uint16_t*) dX, dF, E, cnt, off, bp.data(), 3, nullptr, s); };
    if (fused() || cudaStreamSynchronize(s)) { fprintf(stderr, "fused failed\n"); return 6; }
    std::vector<float> f1((size_t) rows * H), f2(f1.size()), n1(f1.size());
    cudaMemcpy(f1.data(), dF, f1.size() * 4, cudaMemcpyDeviceToHost);
    fused(); cudaStreamSynchronize(s); cudaMemcpy(f2.data(), dF, f2.size() * 4, cudaMemcpyDeviceToHost);
    recon(); gemms();
    if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) { fprintf(stderr, "opt89 failed\n"); return 7; }
    cudaMemcpy(n1.data(), dN, n1.size() * 4, cudaMemcpyDeviceToHost);
    auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b, double& rel, double& mx) {
        double num = 0, den = 0; mx = 0; long long bad = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) b[i] - a[i];
            if (!std::isfinite(b[i])) { ++bad; continue; }
            num += d * d; den += (double) a[i] * a[i]; mx = std::max(mx, std::fabs(d));
        }
        rel = std::sqrt(num / (den > 0 ? den : 1)); return bad;
    };
    double rel_n, mx_n, rel_f, mx_f;
    const long long bad = cmp(f1, n1, rel_n, mx_n); cmp(f1, f2, rel_f, mx_f);
    double rms = 0; for (float v : f1) rms += (double) v * v; rms = std::sqrt(rms / f1.size());
    auto timed = [&](auto&& f) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) f();
        cudaStreamSynchronize(s);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    const double tf = timed(fused), tr = timed(recon), tg = timed(gemms);
    printf("{\"rows\": %d, \"experts\": %d, \"max_rows\": %d, \"rel_l2\": %.3e, \"max_abs\": %.3e, \"nonfinite\": %lld, \"fused_rep_rel_l2\": %.3e, "
           "\"fused_rep_max_abs\": %.3e, \"out_rms\": %.3e, \"fused_ms\": %.3f, \"recon_ms\": %.3f, \"gemms_ms\": %.3f}\n",
           rows, E, maxr, rel_n, mx_n, bad, rel_f, mx_f, rms, tf, tr, tg);
    return 0;
}
