// Opt90 (+ Opt91 relaxed table upload): host side of exl3_strata_dq.fatbin (= runs/opt89/bench89.cu): the prompt path's resident EXL3 experts as reconstruct-once
// + grouped fp16 GEMMs, for a lockstep group (layer-major chunk turns). A per-layer cache of reconstructed W_orig (gate, up, down;
// 9.83 MB per expert) keyed by blob address: the first chunk turn of a layer reconstructs its resident experts, the group's other
// chunk turns reuse them; a new layer empties the cache. Experts that do not fit (cache full, rows over the scratch) come back
// in `fb` for the caller's exl3s_prefill_moe. Same contract as exl3s_prefill_moe: Dm[off[i] + r] = expert_i(Xs[off[i] + r]),
// fp32, unweighted, listed rows overwritten. chain90 (test89): 0.26-0.28 % relative L2 vs the fused kernel on real blobs.
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <cstdlib>
#include <algorithm>
extern "C" __global__ void b89_recon_k3(half* const*, const uint16_t* const*, const half* const*, const half* const*, int) {}
extern "C" __global__ void b89_ggemm_f16(int, int, const int*, const __half* const*, const __half* const*, __half* const*) {}
extern "C" __global__ void b89_ggemm_f32(int, int, const int*, const __half* const*, const __half* const*, float* const*) {}
extern "C" __global__ void b89_silu_mul(__half*, const __half*, long long) {}

namespace {
constexpr int kH = 2560, kI = 640, kPiece = 256;   // GEMM entries of <= 256 rows (2 M tiles): a big expert does not leave a long tail
struct Dq {
    int cap = 0, max_rows = 0, max_ent = 0, layer = -1, used = 0;
    half *W = nullptr, *G = nullptr, *U = nullptr;
    unsigned long long* ring[4] = {}; size_t tab_alloc = 0; int cur = 0;   // Opt91: relaxed uploads (exl3_strata_pf_host.cu tab_ring)
    unsigned long long* dev_tab = nullptr;   // recon: out|pk|su|sv [3 cap] each; gemm: a1|b1|c1 [2 ent], a2|b2|c2 [ent] ; m1 [2 ent] i32, m2 [ent] i32
    std::vector<unsigned long long> host_tab;
    std::unordered_map<unsigned long long, int> slot_of;
    size_t tab_words() const { return (size_t) 12 * cap + 9 * (size_t) max_ent + 2 * (size_t) max_ent; }
};
}  // namespace

// Opt91: tables go up padded to the shim's PIPE_MIN into one of 4 buffers in turn (EXL3S_TAB_RELAX=0: one buffer, exact size)
static bool dq_relax() { static const bool on = [] { const char* e = std::getenv("EXL3S_TAB_RELAX"); return !(e && e[0] == '0'); }(); return on; }
static bool dq_ring(Dq* d) {
    const char* e = std::getenv("TGCU_PIPE_MIN");
    const size_t pm = e ? (size_t) std::atoll(e) : (size_t) 1 << 20;
    d->tab_alloc = dq_relax() ? std::max(d->tab_words() * 8, pm) : d->tab_words() * 8;
    for (int k = 0; k < (dq_relax() ? 4 : 1); ++k)
        if (cudaMalloc((void**) &d->ring[k], d->tab_alloc) != cudaSuccess) return true;
    d->dev_tab = d->ring[0];
    d->host_tab.assign(d->tab_alloc / 8, 0);
    return false;
}

extern "C" void* exl3s_dq_create(int cap, int max_rows, char* err, int errlen) {
    Dq* d = new Dq;
    d->cap = cap; d->max_rows = max_rows; d->max_ent = cap + max_rows / kPiece + 1;
    if (cudaMalloc((void**) &d->W, (size_t) cap * 3 * kH * kI * 2) || cudaMalloc((void**) &d->G, (size_t) max_rows * kI * 2) ||
        cudaMalloc((void**) &d->U, (size_t) max_rows * kI * 2) || dq_ring(d)) {
        std::snprintf(err, (size_t) errlen, "exl3s_dq_create: VRAM (%d experts, %.0f MB)", cap, cap * 3.0 * kH * kI * 2 / 1e6);
        for (void* q : {(void*) d->W, (void*) d->G, (void*) d->U, (void*) d->ring[0], (void*) d->ring[1], (void*) d->ring[2], (void*) d->ring[3]})
            if (q) cudaFree(q);
        cudaGetLastError();   // a failed cudaMalloc is sticky: clear it, or the caller's next cudaGetLastError (the fused path's) reports it
        delete d;
        return nullptr;
    }
    return d;
}

extern "C" size_t exl3s_dq_vram_bytes(void* ctx) {
    const Dq* d = (const Dq*) ctx;
    return (size_t) d->cap * 3 * kH * kI * 2 + (size_t) 2 * d->max_rows * kI * 2 + d->tab_alloc * (dq_relax() ? 4 : 1);
}

extern "C" int exl3s_dq_moe(void* ctx, int layer, const uint16_t* Xs, float* Dm, int n, const int32_t* cnt, const int32_t* off,
                            const unsigned long long* blob, int K, const unsigned* fo, int32_t* fb, int* n_fb, cudaStream_t s) {
    Dq* d = (Dq*) ctx;
    *n_fb = 0;
    if (K != 3) { for (int i = 0; i < n; ++i) fb[(*n_fb)++] = i; return 0; }
    if (layer != d->layer) { d->layer = layer; d->used = 0; d->slot_of.clear(); }
    const int C = d->cap, E = d->max_ent;
    unsigned long long* h = d->host_tab.data();
    unsigned long long *r_out = h, *r_pk = h + 3 * C, *r_su = h + 6 * C, *r_sv = h + 9 * C;   // each [gate nr | up nr | down nr]
    unsigned long long* g = h + 12 * (size_t) C;
    unsigned long long *a1 = g, *b1 = g + 2 * E, *c1 = g + 4 * E, *a2 = g + 6 * E, *b2 = g + 7 * E, *c2 = g + 8 * E;
    int32_t* m1 = (int32_t*) (g + 9 * E);
    int32_t* m2 = m1 + 2 * E;
    std::vector<int> rec;     // slots to reconstruct (indices into the call's arrays)
    struct Piece { int slot, row, c; };
    std::vector<Piece> pcs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (cnt[i] <= 0) continue;
        if (rows + cnt[i] > d->max_rows) { fb[(*n_fb)++] = i; continue; }
        auto it = d->slot_of.find(blob[i]);
        int sl;
        if (it != d->slot_of.end()) sl = it->second;
        else if (d->used < C) { sl = d->used++; d->slot_of.emplace(blob[i], sl); rec.push_back(i); }
        else { fb[(*n_fb)++] = i; continue; }
        for (int r = 0; r < cnt[i]; r += kPiece) pcs.push_back({sl, off[i] + r, cnt[i] - r < kPiece ? cnt[i] - r : kPiece});
        rows += cnt[i];
    }
    const int nr = (int) rec.size(), np = (int) pcs.size();
    if (np == 0) return 0;
    if (np > E) return -1;
    auto Wp = [&](int slot, int w) { return (unsigned long long) (d->W + ((size_t) slot * 3 + w) * kH * kI); };
    for (int j = 0; j < nr; ++j) {
        const int i = rec[j], sl = d->slot_of[blob[i]];
        for (int w = 0; w < 3; ++w) {
            const int t = w * nr + j;
            r_out[t] = Wp(sl, w); r_pk[t] = blob[i] + fo[3 * w]; r_su[t] = blob[i] + fo[3 * w + 1]; r_sv[t] = blob[i] + fo[3 * w + 2];
        }
    }
    int gp = 0, maxp = 0;
    for (int p = 0; p < np; ++p) {
        const Piece& q = pcs[p];
        a1[p] = a1[np + p] = (unsigned long long) (Xs + (size_t) q.row * kH);
        b1[p] = Wp(q.slot, 0); b1[np + p] = Wp(q.slot, 1);
        c1[p] = (unsigned long long) (d->G + (size_t) gp * kI); c1[np + p] = (unsigned long long) (d->U + (size_t) gp * kI);
        m1[p] = m1[np + p] = q.c;
        a2[p] = (unsigned long long) (d->G + (size_t) gp * kI); b2[p] = Wp(q.slot, 2); c2[p] = (unsigned long long) (Dm + (size_t) q.row * kH);
        m2[p] = q.c;
        gp += q.c; if (q.c > maxp) maxp = q.c;
    }
    // a1 / b1 / c1: [gate np | up np] in 2 E-wide sections
    const unsigned long long* D = d->ring[d->cur];
    if (dq_relax()) d->cur = (d->cur + 1) % 4;
    if (cudaMemcpyAsync((void*) D, h, dq_relax() ? d->tab_alloc : d->tab_words() * 8, cudaMemcpyHostToDevice, s) != cudaSuccess) return -2;
    auto P = [&](size_t w) { return (void*) (D + w); };
    const unsigned long long* G0 = D + 12 * (size_t) C;
    if (nr > 0) {
        b89_recon_k3<<<dim3(kI / 128, kH / 128, 2 * nr), 256, 0, s>>>((half* const*) P(0), (const uint16_t* const*) P(3 * C), (const half* const*) P(6 * C),
                                                                   (const half* const*) P(9 * C), kI / 16);
        b89_recon_k3<<<dim3(kH / 128, kI / 128, nr), 256, 0, s>>>((half* const*) P(2 * nr), (const uint16_t* const*) P(3 * C + 2 * nr),
                                                               (const half* const*) P(6 * C + 2 * nr), (const half* const*) P(9 * C + 2 * nr), kH / 16);
    }
    const unsigned mt = (unsigned) (maxp + 127) / 128;
    b89_ggemm_f16<<<dim3(mt, kI / 128, 2 * np), 256, 0, s>>>(kI, kH, (const int*) (G0 + 9 * E), (const __half* const*) G0,
                                                             (const __half* const*) (G0 + 2 * E), (__half* const*) (G0 + 4 * E));
    b89_silu_mul<<<dim3(1024), 256, 0, s>>>(d->G, d->U, (long long) gp * kI);
    b89_ggemm_f32<<<dim3(mt, kH / 128, np), 256, 0, s>>>(kH, kI, (const int*) ((const int32_t*) (G0 + 9 * E) + 2 * E), (const __half* const*) (G0 + 6 * E),
                                                         (const __half* const*) (G0 + 7 * E), (float* const*) (G0 + 8 * E));
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}
