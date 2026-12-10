#include <cuda_fp16.h>
#include <stdint.h>
#define EXL3_PURE_M32 1
#define EXL3_SINGLE_LOOP 1
#define EXL3_PURE_M64 1
#include "exl3_moe_kernel_v5.cuh"

template __global__ void exl3_moe_kernel<3, 128, 1, 16, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 1, 32, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 1, 64, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 1, 16, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 1, 32, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 1, 64, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 2, 16, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 2, 32, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<3, 128, 2, 64, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 2, 16, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 2, 32, false, false>(EXL3_MOE_KERNEL_ARGS);
template __global__ void exl3_moe_kernel<2, 128, 2, 64, false, false>(EXL3_MOE_KERNEL_ARGS);

extern "C" __global__ void exl3s_pf_tables2(const unsigned long long* __restrict__ ent, int n,
                                            unsigned f0, unsigned f1, unsigned f2, unsigned f3, unsigned f4,
                                            unsigned f5, unsigned f6, unsigned f7, unsigned f8,
                                            unsigned long long* __restrict__ tables,
                                            const uint16_t* __restrict__ tok16, int64_t* __restrict__ tok64, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const unsigned off[9] = {f0, f1, f2, f3, f4, f5, f6, f7, f8};
        const unsigned long long b = ent[i];
#pragma unroll
        for (int f = 0; f < 9; ++f) tables[(size_t) f * n + i] = b + off[f];
    }
    if (tok16) {
        const int stride = gridDim.x * blockDim.x;
        for (int r = i; r < rows; r += stride) tok64[r] = (int64_t) tok16[r];
    }
}

extern "C" __global__ void exl3s_pf_gpu_plan(const int32_t* __restrict__ ids,
                                             const unsigned long long* __restrict__ blobs,
                                             int TK, int K_topk, int E, int max_entries, int rows_cap,
                                             unsigned f0, unsigned f1, unsigned f2, unsigned f3, unsigned f4,
                                             unsigned f5, unsigned f6, unsigned f7, unsigned f8,
                                             int64_t* __restrict__ d_cnt,
                                             int64_t* __restrict__ d_base,
                                             unsigned long long* __restrict__ d_ptr,
                                             int32_t* __restrict__ slot_dev,
                                             int64_t* __restrict__ d_tok64) {
    __shared__ int s_cnt[256];
    __shared__ uint32_t s_key[256];
    __shared__ int s_row_off[256];
    __shared__ int s_wsum_r[8];
    __shared__ int s_wsum_c[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < TK; i += 256) {
        const int e = ids[i];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // LPT descending bitonic sort over 256 experts: largest experts run first across all 41 groups!
    const int c_raw = (tid < E) ? s_cnt[tid] : 0;
    s_key[tid] = ((uint32_t) c_raw << 8) | (uint32_t) (255 - tid);
    __syncthreads();
    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < 128) {
                const int pos = 2 * tid - (tid & (stride - 1));
                const int j = pos + stride;
                const bool asc = ((pos & size) != 0);
                const uint32_t a = s_key[pos], b = s_key[j];
                if (asc ? (a > b) : (a < b)) { s_key[pos] = b; s_key[j] = a; }
            }
            __syncthreads();
        }
    }

    const uint32_t kv = s_key[tid];
    const int e_sorted = (int) (255u - (kv & 255u));
    const int c = (int) (kv >> 8);
    const int nc = (c > 0) ? ((c + rows_cap - 1) / rows_cap) : 0;

    int vr = c, vc = nc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int tr = __shfl_up_sync(0xffffffffu, vr, o);
        int tc = __shfl_up_sync(0xffffffffu, vc, o);
        if (lane >= o) { vr += tr; vc += tc; }
    }
    if (lane == 31) { s_wsum_r[warp] = vr; s_wsum_c[warp] = vc; }
    __syncthreads();

    if (warp == 0) {
        int wr = (lane < 8) ? s_wsum_r[lane] : 0;
        int wc = (lane < 8) ? s_wsum_c[lane] : 0;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            int tr = __shfl_up_sync(0xffffffffu, wr, o);
            int tc = __shfl_up_sync(0xffffffffu, wc, o);
            if (lane >= o) { wr += tr; wc += tc; }
        }
        if (lane < 8) { s_wsum_r[lane] = wr; s_wsum_c[lane] = wc; }
    }
    __syncthreads();

    const int warp_r = (warp > 0) ? s_wsum_r[warp - 1] : 0;
    const int warp_c = (warp > 0) ? s_wsum_c[warp - 1] : 0;
    const int roff = warp_r + vr - c;
    const int coff = warp_c + vc - nc;
    const int total_entries = s_wsum_c[7];
    if (e_sorted < E) s_row_off[e_sorted] = roff;

    for (int j = total_entries + tid; j <= max_entries; j += 256) d_cnt[j] = 0;

    if (c > 0) {
        const unsigned foff[9] = {f0, f1, f2, f3, f4, f5, f6, f7, f8};
        const unsigned long long b = blobs[e_sorted];
        for (int k = 0; k < nc; ++k) {
            const int ent = coff + k;
            const int rem = c - k * rows_cap;
            d_cnt[ent] = (int64_t) (rem > rows_cap ? rows_cap : rem);
            d_base[ent] = (int64_t) (roff + k * rows_cap);
#pragma unroll
            for (int f = 0; f < 9; ++f) d_ptr[(size_t) f * max_entries + ent] = b + foff[f];
        }
    }
    __syncthreads();

    for (int i = tid; i < TK; i += 256) {
        const int e = ids[i];
        const int p = atomicAdd(&s_row_off[e], 1);
        slot_dev[i] = p;
        d_tok64[p] = (int64_t) (i / K_topk);
    }
}
