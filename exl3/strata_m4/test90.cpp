// Opt90 library test (card must be free): exl3s_dq_moe (libstrata_exl3_o90) vs exl3s_prefill_moe on one test_exl3s_pf case dir.
// (1) first call of a layer (reconstructs) on xs; (2) second call, same layer, on xs with its rows reversed (must reuse the cache);
// (3) a cache of half the experts: the rest come back in fb and run fused; (4) times: fused, first call (new layer each rep), reuse call.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
static std::vector<char> slurp(const std::string& p) {
    std::vector<char> v; FILE* f = fopen(p.c_str(), "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); v.resize(ftell(f)); fseek(f, 0, SEEK_SET);
    if (fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); fclose(f); return v;
}
static void* up(const void* d, size_t n) { void* p = nullptr; cudaMalloc(&p, n); cudaMemcpy(p, d, n, cudaMemcpyHostToDevice); return p; }
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: test90 LIB DIR\n"); return 2; }
    const std::string dir = argv[2];
    void* lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    auto pf_create = (void* (*)(int, int, const unsigned*, char*, int)) dlsym(lib, "exl3s_pf_create");
    auto fused = (int (*)(void*, const uint16_t*, float*, int, const int32_t*, const int32_t*, const unsigned long long*, int, const unsigned*, cudaStream_t)) dlsym(lib, "exl3s_prefill_moe");
    auto dq_create = (void* (*)(int, int, char*, int)) dlsym(lib, "exl3s_dq_create");
    auto dq = (int (*)(void*, int, const uint16_t*, float*, int, const int32_t*, const int32_t*, const unsigned long long*, int, const unsigned*, int32_t*, int*, cudaStream_t)) dlsym(lib, "exl3s_dq_moe");
    if (!pf_create || !fused || !dq_create || !dq) { fprintf(stderr, "missing symbols\n"); return 1; }
    int E, rows, reps; unsigned long long blob; unsigned o9[9]; int bits = 3;
    FILE* m = fopen((dir + "/meta.txt").c_str(), "r");
    if (!m || fscanf(m, "%d %d %llu %d", &E, &rows, &blob, &reps) != 4) return 3;
    for (int i = 0; i < 9; ++i) if (fscanf(m, "%u", &o9[i]) != 1) return 3;
    if (fscanf(m, "%d", &bits) != 1) bits = 3;
    fclose(m);
    auto slots = slurp(dir + "/slots.bin"), xs = slurp(dir + "/xs.bin"), cntb = slurp(dir + "/cnt.bin"), offb = slurp(dir + "/off.bin");
    if (slots.size() != (size_t) E * blob || xs.size() != (size_t) rows * 2560 * 2) return 5;
    const int32_t* cnt = (const int32_t*) cntb.data(); const int32_t* off = (const int32_t*) offb.data();
    std::vector<char> xr(xs.size());   // rows reversed
    for (int r = 0; r < rows; ++r) std::copy_n(xs.data() + (size_t) (rows - 1 - r) * 5120, 5120, xr.data() + (size_t) r * 5120);
    char err[256] = {};
    void* pctx = pf_create(2048 * 10, 256, o9, err, sizeof err);
    void* full = dq_create(E, 32768, err, sizeof err);
    void* half_c = dq_create(E / 2, 32768, err, sizeof err);
    if (!pctx || !full || !half_c) { fprintf(stderr, "%s\n", err); return 4; }
    char* dS = (char*) up(slots.data(), slots.size());
    uint16_t* X1 = (uint16_t*) up(xs.data(), xs.size()); uint16_t* X2 = (uint16_t*) up(xr.data(), xr.size());
    const size_t ob = (size_t) rows * 2560 * 4;
    float *dF = nullptr, *dN = nullptr; cudaMalloc(&dF, ob); cudaMalloc(&dN, ob);
    std::vector<unsigned long long> bp(E);
    for (int i = 0; i < E; ++i) bp[i] = (unsigned long long) dS + (unsigned long long) i * blob;
    cudaStream_t s; cudaStreamCreate(&s);
    std::vector<int32_t> fb(E); int nfb = 0;
    std::vector<float> a((size_t) rows * 2560), b(a.size());
    auto rel = [&](double& mx) { double num = 0, den = 0; mx = 0; for (size_t i = 0; i < a.size(); ++i) { const double d = (double) b[i] - a[i];
        if (!std::isfinite(b[i])) return 1e9; num += d * d; den += (double) a[i] * a[i]; mx = std::max(mx, std::fabs(d)); } return std::sqrt(num / den); };
    auto get = [&](float* d, std::vector<float>& v) { cudaStreamSynchronize(s); cudaMemcpy(v.data(), d, ob, cudaMemcpyDeviceToHost); };
    auto run_fb = [&](const uint16_t* X) {   // the caller's fallback for the experts dq handed back
        std::vector<unsigned long long> bb; std::vector<int32_t> cc, oo;
        for (int i = 0; i < nfb; ++i) { bb.push_back(bp[fb[i]]); cc.push_back(cnt[fb[i]]); oo.push_back(off[fb[i]]); }
        return nfb ? fused(pctx, X, dN, nfb, cc.data(), oo.data(), bb.data(), bits, nullptr, s) : 0;
    };
    double mx1, mx2, mx3;
    cudaMemset(dF, 0, ob); cudaMemset(dN, 0, ob);
    if (fused(pctx, X1, dF, E, cnt, off, bp.data(), bits, nullptr, s)) return 6;
    get(dF, a);
    if (dq(full, 24, X1, dN, E, cnt, off, bp.data(), bits, o9, fb.data(), &nfb, s) || run_fb(X1)) return 7;
    get(dN, b); const double r1 = rel(mx1); const int fb1 = nfb;
    cudaMemset(dF, 0, ob); cudaMemset(dN, 0, ob);
    fused(pctx, X2, dF, E, cnt, off, bp.data(), bits, nullptr, s); get(dF, a);
    if (dq(full, 24, X2, dN, E, cnt, off, bp.data(), bits, o9, fb.data(), &nfb, s) || run_fb(X2)) return 7;
    get(dN, b); const double r2 = rel(mx2); const int fb2 = nfb;
    cudaMemset(dN, 0, ob);
    if (dq(half_c, 24, X2, dN, E, cnt, off, bp.data(), bits, o9, fb.data(), &nfb, s) || run_fb(X2)) return 7;
    get(dN, b); const double r3 = rel(mx3); const int fb3 = nfb;
    auto timed = [&](auto&& f) { const auto t0 = std::chrono::steady_clock::now(); for (int r = 0; r < reps; r++) f(r); cudaStreamSynchronize(s);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps; };
    const double tf = timed([&](int) { fused(pctx, X1, dF, E, cnt, off, bp.data(), bits, nullptr, s); });
    const double tfirst = timed([&](int r) { dq(full, 1000 + r, X1, dN, E, cnt, off, bp.data(), bits, o9, fb.data(), &nfb, s); });
    const double treuse = timed([&](int) { dq(full, 1000 + reps - 1, X1, dN, E, cnt, off, bp.data(), bits, o9, fb.data(), &nfb, s); });
    printf("{\"rows\": %d, \"experts\": %d, \"first_rel_l2\": %.3e, \"first_max_abs\": %.3e, \"first_fb\": %d, \"reuse_rel_l2\": %.3e, \"reuse_max_abs\": %.3e, "
           "\"reuse_fb\": %d, \"half_cache_rel_l2\": %.3e, \"half_cache_fb\": %d, \"fused_ms\": %.3f, \"dq_first_ms\": %.3f, \"dq_reuse_ms\": %.3f}\n",
           rows, E, r1, mx1, fb1, r2, mx2, fb2, r3, fb3, tf, tfirst, treuse);
    return 0;
}
