// M4: the EXL3 device module Strata loads (libstrata_exl3.dylib embeds this fatbin; host side strata_m4/exl3_strata_host.cu).
// Decode (verify windows, graph-captured): exl3_plan_kernel (residency -> pointer tables), exl3s_f2h (MoE input to fp16),
// exllamav3 exl3_moe_coop rot / A / B (vendored unmodified, 3 bpw MUL1, wide tiles).  Prefill (FP16 fallback arm):
// exl3_recon_had_k3_cb2 (W_orig fp16 [k, n]) + exl3s_gu_interleave / exl3s_transpose into Strata's dq_gu / dq_d layout.
// Build: `build.sh exl3_strata`.
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#define EXL3_MOE_COOP_DEFINE_ROT
#include "vendor/exllamav3_ext/quant/exl3_moe_coop_kernel.cuh"
#include "exl3_plan.cu"

namespace exl3_moe_coop_ns {
template __global__ void exl3_moe_coop_a_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 2, true, false>(const MoeCoopParams);   // mixed precision: 2 bpw layers
template __global__ void exl3_moe_coop_b_kernel<2, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<2, 1, true, false>(const MoeCoopParams);
}

// x fp32 rows (stride x_stride) -> fp16 [rows, H]
extern "C" __global__ void exl3s_f2h(const float* __restrict__ x, int x_stride, half* __restrict__ y, int rows, int H) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * H) return;
    const int64_t r = i / H, c = i % H;
    y[i] = __float2half_rn(x[r * x_stride + c]);
}

// gate / up W_orig [K_in = 2560][n = 640] (fp16) -> dq_gu [1280][2560]: row 2k = gate column k, row 2k+1 = up column k
// (Strata's interleaved gate/up rows, swiglu_interleaved).  32x32 tiles through shared memory.
extern "C" __global__ void exl3s_gu_interleave(const half* __restrict__ g, const half* __restrict__ u,
                                               half* __restrict__ dq, int k_in, int n) {
    __shared__ half tg[32][33], tu[32][33];
    const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;   // c: output column (0..n), r: input row (0..k_in)
    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        tg[j][threadIdx.x] = g[(size_t) (r0 + j) * n + c0 + threadIdx.x];
        tu[j][threadIdx.x] = u[(size_t) (r0 + j) * n + c0 + threadIdx.x];
    }
    __syncthreads();
    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        const int c = c0 + j;
        dq[(size_t) (2 * c) * k_in + r0 + threadIdx.x] = tg[threadIdx.x][j];
        dq[(size_t) (2 * c + 1) * k_in + r0 + threadIdx.x] = tu[threadIdx.x][j];
    }
}

// W [rows][cols] -> W^T [cols][rows] (down: W_orig [640][2560] -> dq_d [2560][640])
extern "C" __global__ void exl3s_transpose(const half* __restrict__ w, half* __restrict__ t, int rows, int cols) {
    __shared__ half tile[32][33];
    const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    for (int j = threadIdx.y; j < 32; j += blockDim.y) tile[j][threadIdx.x] = w[(size_t) (r0 + j) * cols + c0 + threadIdx.x];
    __syncthreads();
    for (int j = threadIdx.y; j < 32; j += blockDim.y) t[(size_t) (c0 + j) * rows + r0 + threadIdx.x] = tile[threadIdx.x][j];
}

// Resident-only routing (STRATA_EXL3_RESIDENT_ONLY=1): the router's logits of experts not in the VRAM cache -> -inf, so
// the model's own top-k (softmax over all, top 10, renormalised) selects among resident experts only = a prune to the
// resident set with the router renormalised.  One block per token row; a row whose layer has fewer than k resident
// experts is left as it is.
extern "C" __global__ void exl3s_mask_logits(float* __restrict__ logits, int NE, const int32_t* __restrict__ res, int k) {
    __shared__ int cnt;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    int c = 0;
    for (int e = threadIdx.x; e < NE; e += blockDim.x) c += res[e] >= 0;
    atomicAdd(&cnt, c);
    __syncthreads();
    if (cnt < k) return;
    float* row = logits + (size_t) blockIdx.x * NE;
    for (int e = threadIdx.x; e < NE; e += blockDim.x)
        if (res[e] < 0) row[e] = -INFINITY;
}

// Fused plan + fp32->fp16 + input Hadamard rotation for decode (rows > 1):
// replaces exl3s_f2h + exl3_plan_kernel + exl3_moe_coop_rot_kernel (3 launches -> 1, -80 launches/window).
extern "C" __global__ void __launch_bounds__(exl3_moe_coop_ns::THREADS)
exl3_plan_rot_f32_kernel(const Exl3PlanParams pp, const MoeCoopParams p, const float* __restrict__ x, int x_stride) {
    using namespace exl3_moe_coop_ns;
    __shared__ int16_t sh_order[MAX_SLOTS];
    __shared__ int16_t sh_local[MAX_SLOTS];
    __shared__ int sh_scan[WK];
    __shared__ int sh_res[4];
    const int t = threadIdx.x;
    const int warp = t / 32;
    const int lane = t % 32;
    if (blockIdx.x == 0) {
        bool miss = false;
        if (t < pp.n) {
            const int e = pp.ids[t];
            const int sl = pp.res[e];
            miss = sl < 0;
            const unsigned long long base =
                miss ? pp.zero_blob
                     : pp.cache_base + (pp.slot_off ? pp.slot_off[sl] : (unsigned long long) sl * (unsigned long long) pp.blob);
            #pragma unroll
            for (int f = 0; f < 9; ++f) pp.tables[(size_t) f * pp.n_expert + e] = (long long) (base + pp.field_off[f]);
            pp.sel[t] = e;
            pp.rw[t] = miss ? __float2half(0.0f) : __float2half_rn(pp.w[t]);
        }
        const int misses = __syncthreads_count(miss);
        if (t == 0) *pp.n_miss = misses;
        build_runs(p, sh_order, sh_local, sh_scan, sh_res);
    }
    const int nproj = p.gated ? 2 : 1;
    const int chunks = p.Hi / 128;
    const int slots = p.bsz * p.topk;
    const int item = blockIdx.x * (THREADS / 32) + warp;
    if (item >= slots * chunks * nproj) return;
    const int s = item / (chunks * nproj);
    const int rem = item % (chunks * nproj);
    const int c = rem / nproj;
    const bool is_gate = p.gated && (rem % nproj) == 0;
    const int row = s / p.topk;
    const int e = pp.ids[s];
    const int sl = pp.res[e];
    const unsigned long long base =
        sl < 0 ? pp.zero_blob
               : pp.cache_base + (pp.slot_off ? pp.slot_off[sl] : (unsigned long long) sl * (unsigned long long) pp.blob);
    const half* suh = (const half*) (base + pp.field_off[is_gate ? 1 : 4]);
    half* dst = (is_gate ? p.had_g : p.had_u) + (size_t) s * p.Hi;
    const int col = c * 128 + lane * 4;
    const float* xr = x + (size_t) row * x_stride;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (col + 3 < p.H) {
        if ((x_stride & 3) == 0) {
            const float4 fv = *reinterpret_cast<const float4*>(xr + col);
            v0 = __half2float(__float2half_rn(fv.x));
            v1 = __half2float(__float2half_rn(fv.y));
            v2 = __half2float(__float2half_rn(fv.z));
            v3 = __half2float(__float2half_rn(fv.w));
        } else {
            v0 = __half2float(__float2half_rn(xr[col + 0]));
            v1 = __half2float(__float2half_rn(xr[col + 1]));
            v2 = __half2float(__float2half_rn(xr[col + 2]));
            v3 = __half2float(__float2half_rn(xr[col + 3]));
        }
    } else {
        if (col + 0 < p.H) v0 = __half2float(__float2half_rn(xr[col + 0]));
        if (col + 1 < p.H) v1 = __half2float(__float2half_rn(xr[col + 1]));
        if (col + 2 < p.H) v2 = __half2float(__float2half_rn(xr[col + 2]));
    }
    scale_h4(suh + col, v0, v1, v2, v3);
    had128(v0, v1, v2, v3, lane);
    store_h4(dst + col, v0, v1, v2, v3);
}
