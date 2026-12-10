#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>
#include <cstdlib>
#include "../vendor/exllamav3_ext/quant/exl3_moe_common.cuh"
#ifdef EXL3_MOE_K_OVERRIDE
#undef MOE_TILESIZE_K
#define MOE_TILESIZE_K EXL3_MOE_K_OVERRIDE
#endif
#include "../vendor/exllamav3_ext/quant/exl3_devctx.cuh"

#define EXL3_MOE_STUB_ARGS                                                                                             \
    const half*, half*, half*, half*, half*, float*, const uint16_t**, const half**, const half**, const uint16_t**,  \
    const half**, const half**, const uint16_t**, const half**, const half**, const long*, const long*, const half*,  \
    const int, const int, const int, const int, const int, const int, const float, const int, const int, const int,   \
    const int, int*, float*, const long*, const int, const int
static_assert(sizeof(long) == sizeof(int64_t), "long must be 64-bit");
template <int t_bits, int MOE_TILESIZE_N, int cb, int M_TILE, bool t_half, bool PIPE>
__global__ void exl3_moe_kernel(EXL3_MOE_STUB_ARGS) {}
template __global__ void exl3_moe_kernel<3, 128, 1, 16, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 1, 32, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 1, 64, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 1, 16, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 1, 32, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 1, 64, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 2, 16, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 2, 32, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 2, 64, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 2, 16, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 2, 32, false, false>(EXL3_MOE_STUB_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 2, 64, false, false>(EXL3_MOE_STUB_ARGS);
extern "C" __global__ void exl3s_pf_gpu_plan(const int32_t*, const unsigned long long*, int, int, int, int, int,
                                             unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                             int64_t*, int64_t*, unsigned long long*, int32_t*, int64_t*) {}
extern "C" __global__ void exl3s_pf_tables2(const unsigned long long*, int, unsigned, unsigned, unsigned, unsigned, unsigned,
                                            unsigned, unsigned, unsigned, unsigned, unsigned long long*,
                                            const uint16_t*, int64_t*, int) {}

namespace {
typedef void (*MoeKernel)(EXL3_MOE_STUB_ARGS);
constexpr int kH = 2048, kI = 512, kRowsCap = 256;
constexpr int kTier1 = 16, kTier2 = 32;
struct Pf {
    int sms = 82, groups_max = 10, smem = 0, max_entries = 0, max_rows = 0, codebook = 1;
    unsigned field_off[9] = {};
    half *ts_g = nullptr, *ts_u = nullptr, *ti_g = nullptr, *ti_u = nullptr;
    half *d_ones = nullptr;
    int* locks = nullptr;
    unsigned char* dev_up = nullptr;
    int64_t* d_tok64 = nullptr;
    unsigned long long* d_ptr = nullptr;
    unsigned char* host_up = nullptr;
    bool attr_set = false;
};
size_t up_bytes(int E, int R) { return (size_t) E * 8 + (size_t) (E + 1) * 8 + (size_t) E * 8 + (size_t) R * 2 + 64; }
}  // namespace

extern "C" void* exl3s_pf_create(int max_rows, int max_experts, const unsigned* field_off, char* err, int errlen) {
    auto fail = [&](const char* m) { std::snprintf(err, (size_t) errlen, "exl3s_pf_create: %s", m); return (void*) nullptr; };
    Pf* p = new Pf;
    std::memcpy(p->field_off, field_off, sizeof p->field_off);
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    if (cudaDeviceGetAttribute(&p->sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || p->sms <= 0) p->sms = 82;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || optin <= 0) optin = 99 * 1024;
    p->smem = std::min(optin, 56 * 1024);
    int g_env = std::getenv("EXL3_PF_GROUPS") ? std::atoi(std::getenv("EXL3_PF_GROUPS")) : 0;
    p->groups_max = g_env > 0 ? std::min(g_env, MOE_MAX_GROUPS) : std::min(p->sms / MOE_SMS_PER_EXPERT, MOE_MAX_GROUPS);
    p->max_rows = max_rows;
    p->max_entries = max_experts + max_rows / kRowsCap + 1;
    const size_t g = (size_t) p->groups_max * kRowsCap;
    const size_t lock_ints = (size_t) MOE_SCHED_OFFSET + MOE_SCHED_INTS;
    if (cudaMalloc((void**) &p->ts_g, g * kH * 2) || cudaMalloc((void**) &p->ts_u, g * kH * 2) ||
        cudaMalloc((void**) &p->ti_g, g * kI * 2) || cudaMalloc((void**) &p->ti_u, g * kI * 2) ||
        cudaMalloc((void**) &p->locks, lock_ints * 4) || cudaMemset(p->locks, 0, lock_ints * 4) ||
        cudaMalloc((void**) &p->d_ones, (size_t) max_rows * 2) ||
        cudaMalloc((void**) &p->dev_up, up_bytes(p->max_entries, max_rows)) ||
        cudaMalloc((void**) &p->d_tok64, (size_t) max_rows * 8) ||
        cudaMalloc((void**) &p->d_ptr, (size_t) 9 * p->max_entries * 8))
        return fail("VRAM");
    std::vector<uint16_t> ones((size_t) max_rows, 0x3C00);
    if (cudaMemcpy(p->d_ones, ones.data(), (size_t) max_rows * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("ones H2D");
    if (cudaMallocHost((void**) &p->host_up, up_bytes(p->max_entries, max_rows)) != cudaSuccess)
        p->host_up = (unsigned char*) std::malloc(up_bytes(p->max_entries, max_rows));
    return p;
}

extern "C" void exl3s_pf_destroy(void* ctx) {
    if (!ctx) return;
    Pf* p = (Pf*) ctx;
    cudaFree(p->ts_g); cudaFree(p->ts_u); cudaFree(p->ti_g); cudaFree(p->ti_u);
    cudaFree(p->locks); cudaFree(p->d_ones); cudaFree(p->dev_up); cudaFree(p->d_tok64); cudaFree(p->d_ptr);
    delete p;
}

extern "C" int exl3s_pf_set_codebook(void* ctx, int codebook) {
    if (codebook != 1 && codebook != 2) return -1;
    ((Pf*) ctx)->codebook = codebook;
    return 0;
}

extern "C" size_t exl3s_pf_vram_bytes(void* ctx) {
    Pf* p = (Pf*) ctx;
    const size_t g = (size_t) p->groups_max * kRowsCap;
    return g * (kH + kI) * 4 + ((size_t) MOE_SCHED_OFFSET + MOE_SCHED_INTS) * 4 +
           up_bytes(p->max_entries, p->max_rows) + (size_t) p->max_rows * 10 + (size_t) 9 * p->max_entries * 8;
}

static size_t calc_tier_smem(int tier, int K_bits, int max_smem) {
    const int mt = (tier == 0) ? 16 : (tier == 1 ? 32 : 64);
    const int tbk = MOE_TILESIZE_K / 16;
    const int tbm = mt / 16;
    const int sh_a = mt * MOE_TILESIZE_K;
    const int sh_b = tbk * 8 * (16 * K_bits);
    const int sh_c = 4 * EXL3_GEMM_BASE_THREADS * 2 * tbm;
    const size_t need = (size_t) MOE_SH_STAGES * (2 * sh_a + 2 * sh_b) + 4 * sh_c;
    return std::min((size_t) max_smem, ((need + 1023) / 1024) * 1024);
}
static int prefill_moe_impl(void* ctx, const uint16_t* Xs, float* Dm, int n_experts, const int32_t* cnt,
                            const int32_t* off, const unsigned long long* blob, int K, const unsigned* field_off,
                            const int32_t* tok, cudaStream_t s) {
    Pf* p = (Pf*) ctx;
    struct Ent { unsigned long long b; int off, cnt; };
    std::vector<Ent> ent;
    ent.reserve((size_t) p->max_entries);
    int rows = 0;
    for (int i = 0; i < n_experts; ++i)
        for (int r = 0; r < cnt[i]; r += kRowsCap) {
            ent.push_back({blob[i], off[i] + r, std::min(kRowsCap, cnt[i] - r)});
            rows += ent.back().cnt;
        }
    const int E = (int) ent.size();
    if (E == 0) return 0;
    if (E > p->max_entries || rows > p->max_rows || rows > 65535) return -1;
    static const int t1_ = std::getenv("EXL3_PF_T1") ? std::atoi(std::getenv("EXL3_PF_T1")) : kTier1;
    static const int t2_ = std::getenv("EXL3_PF_T2") ? std::atoi(std::getenv("EXL3_PF_T2")) : kTier2;
    unsigned char* h = p->host_up;
    unsigned long long* t_ent = (unsigned long long*) h;
    int64_t* t_cnt = (int64_t*) (t_ent + E);
    int64_t* t_base = t_cnt + E + 1;
    uint16_t* t_tok16 = (uint16_t*) (t_base + E);
    int at = 0, n_t[3] = {0, 0, 0};
    for (int i = 0; i < E; ++i) {
        t_ent[i] = ent[i].b; t_cnt[i] = ent[i].cnt; t_base[i] = ent[i].off;
        if (tok) {
            const int32_t* src = tok + ent[i].off;
            for (int r = 0; r < ent[i].cnt; ++r) t_tok16[at + r] = (uint16_t) src[r];
        } else {
            const int base = ent[i].off;
            for (int r = 0; r < ent[i].cnt; ++r) t_tok16[at + r] = (uint16_t) (base + r);
        }
        at += ent[i].cnt;
        ++n_t[ent[i].cnt > t2_ ? 2 : ent[i].cnt > t1_ ? 1 : 0];
    }
    t_cnt[E] = 0;
    const size_t bytes = (size_t) ((unsigned char*) (t_tok16 + rows) - h);
    if (cudaMemcpyAsync(p->dev_up, h, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) return -2;
    unsigned char* d = p->dev_up;
    const unsigned long long* d_ent = (const unsigned long long*) d;
    const int64_t* d_cnt = (const int64_t*) (d_ent + E);
    const int64_t* d_base = d_cnt + E + 1;
    const uint16_t* d_tok16 = (const uint16_t*) (d_base + E);
    const unsigned* f = field_off ? field_off : p->field_off;
    const int tb_blocks = std::max((E + 255) / 256, std::min(64, (rows + 255) / 256));
    exl3s_pf_tables2<<<tb_blocks, 256, 0, s>>>(d_ent, E, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8],
                                               p->d_ptr, d_tok16, p->d_tok64, rows);

    MoeKernel k3_1[3] = {exl3_moe_kernel<3, 128, 1, 16, false, false>, exl3_moe_kernel<3, 128, 1, 32, false, false>, exl3_moe_kernel<3, 128, 1, 64, false, false>};
    MoeKernel k2_1[3] = {exl3_moe_kernel<2, 128, 1, 16, false, false>, exl3_moe_kernel<2, 128, 1, 32, false, false>, exl3_moe_kernel<2, 128, 1, 64, false, false>};
    MoeKernel k3_2[3] = {exl3_moe_kernel<3, 128, 2, 16, false, false>, exl3_moe_kernel<3, 128, 2, 32, false, false>, exl3_moe_kernel<3, 128, 2, 64, false, false>};
    MoeKernel k2_2[3] = {exl3_moe_kernel<2, 128, 2, 16, false, false>, exl3_moe_kernel<2, 128, 2, 32, false, false>, exl3_moe_kernel<2, 128, 2, 64, false, false>};
    if (!p->attr_set) {
        for (MoeKernel* arr : {k3_1, k2_1, k3_2, k2_2})
            for (int j = 0; j < 3; ++j)
                if (cudaFuncSetAttribute((const void*) arr[j], cudaFuncAttributeMaxDynamicSharedMemorySize, p->smem) != cudaSuccess) return -3;
        p->attr_set = true;
    }
    if (K != 2 && K != 3) return -1;
    MoeKernel* kern = (K == 3) ? (p->codebook == 1 ? k3_1 : k3_2) : (p->codebook == 1 ? k2_1 : k2_2);
    const int lo[3] = {1, t1_ + 1, t2_ + 1}, hi[3] = {t1_, t2_, kRowsCap};
    unsigned long long* d_ptr = p->d_ptr;
    const uint16_t** gt = (const uint16_t**) (d_ptr + 0 * (size_t) E); const half** gs = (const half**) (d_ptr + 1 * (size_t) E);
    const half** gv = (const half**) (d_ptr + 2 * (size_t) E);       const uint16_t** ut = (const uint16_t**) (d_ptr + 3 * (size_t) E);
    const half** us = (const half**) (d_ptr + 4 * (size_t) E);       const half** uv = (const half**) (d_ptr + 5 * (size_t) E);
    const uint16_t** dt = (const uint16_t**) (d_ptr + 6 * (size_t) E); const half** ds = (const half**) (d_ptr + 7 * (size_t) E);
    const half** dv = (const half**) (d_ptr + 8 * (size_t) E);
    const int64_t* d_tok = p->d_tok64;
    const half* d_w = p->d_ones;
    for (int tier = 2; tier >= 0; --tier) {
        if (!n_t[tier]) continue;
        const int groups = std::min(p->groups_max, n_t[tier]);
        static const int w_env = std::getenv("EXL3_PF_WIDTH") ? std::atoi(std::getenv("EXL3_PF_WIDTH")) : 0;
        const int width = w_env > 0 ? std::min(w_env, p->sms / groups) : std::min(p->sms / groups, MOE_MAX_SMS_PER_EXPERT);
        const half* hs = (const half*) Xs;
        int hidden = kH, inter = kI, ne = E, nept = 1, mtpe = kRowsCap, conc = groups, act = MOE_ACT_SILU, K3 = 2 * K;
        float act_limit = 0.0f;
        int c_lo = lo[tier], c_hi = hi[tier];
        float* out_state = Dm;
        void* args[] = {&hs, &p->ts_g, &p->ts_u, &p->ti_g, &p->ti_u, &out_state, &gt, &gs, &gv, &ut, &us, &uv, &dt, &ds, &dv,
                        &d_cnt, &d_tok, &d_w, &hidden, &inter, &ne, &nept, &mtpe, &conc, &act_limit, &act, &K3, &K3, &K3,
                        &p->locks, &Dm, &d_base, &c_lo, &c_hi};
        if (cudaLaunchKernel((const void*) kern[tier], dim3(width, 1, groups), dim3(EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16),
                             args, calc_tier_smem(tier, K, p->smem), s) != cudaSuccess)
            return -4;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -5;
}

extern "C" int exl3s_prefill_moe(void* ctx, const uint16_t* Xs, float* Dm, int n_experts, const int32_t* cnt,
                                 const int32_t* off, const unsigned long long* blob, int K, const unsigned* field_off,
                                 cudaStream_t s) {
    return prefill_moe_impl(ctx, Xs, Dm, n_experts, cnt, off, blob, K, field_off, nullptr, s);
}

extern "C" int exl3s_prefill_moe_tok(void* ctx, const uint16_t* X, float* Dm, int n_experts, const int32_t* cnt,
                                     const int32_t* off, const unsigned long long* blob, int K, const unsigned* field_off,
                                     const int32_t* tok, cudaStream_t s) {
    return prefill_moe_impl(ctx, X, Dm, n_experts, cnt, off, blob, K, field_off, tok, s);
}

extern "C" int exl3s_prefill_moe_gpu(void* ctx, const uint16_t* X, float* Dm,
                                     const int32_t* ids, int32_t* slot_dev,
                                     const unsigned long long* d_blobs,
                                     int T, int K_topk, int n_experts,
                                     int K_bits, const unsigned* field_off,
                                     cudaStream_t s) {
    Pf* p = (Pf*) ctx;
    if (!p || !X || !Dm || !ids || !slot_dev || !d_blobs || T <= 0 || K_topk <= 0 || n_experts <= 0 || n_experts > 256)
        return -1;
    const int TK = T * K_topk;
    if (TK > p->max_rows) return -1;
    if (K_bits != 2 && K_bits != 3) return -1;

    const int E_max = p->max_entries;
    int64_t* d_cnt = (int64_t*) p->dev_up;
    int64_t* d_base = d_cnt + (E_max + 1);
    const unsigned* f = field_off ? field_off : p->field_off;

    exl3s_pf_gpu_plan<<<1u, 256u, 0, s>>>(
        ids, d_blobs, TK, K_topk, n_experts, E_max, kRowsCap,
        f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8],
        d_cnt, d_base, p->d_ptr, slot_dev, p->d_tok64);

    MoeKernel k3_1[3] = {exl3_moe_kernel<3, 128, 1, 16, false, false>, exl3_moe_kernel<3, 128, 1, 32, false, false>, exl3_moe_kernel<3, 128, 1, 64, false, false>};
    MoeKernel k2_1[3] = {exl3_moe_kernel<2, 128, 1, 16, false, false>, exl3_moe_kernel<2, 128, 1, 32, false, false>, exl3_moe_kernel<2, 128, 1, 64, false, false>};
    MoeKernel k3_2[3] = {exl3_moe_kernel<3, 128, 2, 16, false, false>, exl3_moe_kernel<3, 128, 2, 32, false, false>, exl3_moe_kernel<3, 128, 2, 64, false, false>};
    MoeKernel k2_2[3] = {exl3_moe_kernel<2, 128, 2, 16, false, false>, exl3_moe_kernel<2, 128, 2, 32, false, false>, exl3_moe_kernel<2, 128, 2, 64, false, false>};
    if (!p->attr_set) {
        for (MoeKernel* arr : {k3_1, k2_1, k3_2, k2_2})
            for (int j = 0; j < 3; ++j)
                if (cudaFuncSetAttribute((const void*) arr[j], cudaFuncAttributeMaxDynamicSharedMemorySize, p->smem) != cudaSuccess) return -3;
        p->attr_set = true;
    }
    MoeKernel* kern = (K_bits == 3) ? (p->codebook == 1 ? k3_1 : k3_2) : (p->codebook == 1 ? k2_1 : k2_2);

    unsigned long long* d_ptr = p->d_ptr;
    const uint16_t** gt = (const uint16_t**) (d_ptr + 0 * (size_t) E_max); const half** gs = (const half**) (d_ptr + 1 * (size_t) E_max);
    const half** gv = (const half**) (d_ptr + 2 * (size_t) E_max);       const uint16_t** ut = (const uint16_t**) (d_ptr + 3 * (size_t) E_max);
    const half** us = (const half**) (d_ptr + 4 * (size_t) E_max);       const half** uv = (const half**) (d_ptr + 5 * (size_t) E_max);
    const uint16_t** dt = (const uint16_t**) (d_ptr + 6 * (size_t) E_max); const half** ds = (const half**) (d_ptr + 7 * (size_t) E_max);
    const half** dv = (const half**) (d_ptr + 8 * (size_t) E_max);
    const int64_t* d_tok = p->d_tok64;
    const half* d_w = p->d_ones;

    static const int t1_env = std::getenv("EXL3_PF_T1") ? std::atoi(std::getenv("EXL3_PF_T1")) : 0;
    static const int t2_env = std::getenv("EXL3_PF_T2") ? std::atoi(std::getenv("EXL3_PF_T2")) : kTier2;
    static const int t0_tk  = std::getenv("EXL3_PF_T0_TK") ? std::atoi(std::getenv("EXL3_PF_T0_TK")) : 2048;
    const int t2_ = t2_env;
    const int groups_cap = std::min(p->groups_max, std::max(1, TK / 2));
    static const int w_env = std::getenv("EXL3_PF_WIDTH") ? std::atoi(std::getenv("EXL3_PF_WIDTH")) : 0;

    const int block_slots = (MOE_TILESIZE_K == 16) ? (p->sms * 2) : p->sms;
    auto launch_tier = [&](int tier, int c_lo, int c_hi) -> int {
        const int groups = groups_cap;
        const int width = w_env > 0 ? w_env : std::max(1, std::min(block_slots / groups, MOE_MAX_SMS_PER_EXPERT));
        const half* hs = (const half*) X;
        int hidden = kH, inter = kI, ne = E_max, nept = 1, mtpe = kRowsCap, conc = groups, act = MOE_ACT_SILU, K3 = 2 * K_bits;
        float act_limit = 0.0f;
        float* out_state = Dm;
        void* args[] = {&hs, &p->ts_g, &p->ts_u, &p->ti_g, &p->ti_u, &out_state, &gt, &gs, &gv, &ut, &us, &uv, &dt, &ds, &dv,
                        &d_cnt, &d_tok, &d_w, &hidden, &inter, &ne, &nept, &mtpe, &conc, &act_limit, &act, &K3, &K3, &K3,
                        &p->locks, &Dm, &d_base, &c_lo, &c_hi};
        if (cudaLaunchKernel((const void*) kern[tier], dim3(width, 1, groups), dim3(EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16),
                             args, calc_tier_smem(tier, K_bits, p->smem), s) != cudaSuccess)
            return -4;
        return 0;
    };

    if (t0_tk > 0 && TK <= t0_tk) {
        if (int rc = launch_tier(0, 1, kRowsCap); rc != 0) return rc;
    } else if (t2_ >= kRowsCap) {
        if (int rc = launch_tier(1, 1, kRowsCap); rc != 0) return rc;
    } else if (t1_env > 0 && t1_env < t2_) {
        if (int rc = launch_tier(2, t2_ + 1, kRowsCap); rc != 0) return rc;
        if (int rc = launch_tier(1, t1_env + 1, t2_); rc != 0) return rc;
        if (int rc = launch_tier(0, 1, t1_env); rc != 0) return rc;
    } else {
        if (int rc = launch_tier(2, t2_ + 1, kRowsCap); rc != 0) return rc;
        if (int rc = launch_tier(1, 1, t2_); rc != 0) return rc;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -5;
}
