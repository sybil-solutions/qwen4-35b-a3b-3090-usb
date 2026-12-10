#define MOE_COOP_WK_OVERRIDE 8
#define MOE_COOP_WNT_OVERRIDE 2
#define MOE_COOP_MAX_BPW 3
#define exl3_moe_coop_ns exl3_moe_coop_a8w2
#include <cuda_fp16.h>
#include <cstdint>
#include "../vendor/exllamav3_ext/quant/exl3_moe_coop.cuh"
namespace exl3_moe_coop_ns {
template <int bits, int cb, bool WIDE, bool HALF> __global__ void exl3_moe_coop_a_kernel(const MoeCoopParams) {}
template __global__ void exl3_moe_coop_a_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 1, true, false>(const MoeCoopParams);
}
extern "C" int exl3s_a8w2_launch(int bits, int codebook, int slots, int I, int ks, int H, const MoeCoopParams* pp, cudaStream_t s) {
    const MoeCoopParams p = *pp;
    const int grid = slots * 2 * (I / 128) * ks;
    // WK=8, WNT=2, MAX_BPW=3: H*2 + 8*8*32*4 + 8*(2*8*3)*4
    const int smem = H * 2 + 8 * 8 * 32 * 4 + 8 * (2 * 8 * 3) * 4;
    if (bits == 2 && codebook == 1) exl3_moe_coop_ns::exl3_moe_coop_a_kernel<2, 1, true, false><<<grid, 256, smem, s>>>(p);
    else if (bits == 2) exl3_moe_coop_ns::exl3_moe_coop_a_kernel<2, 2, true, false><<<grid, 256, smem, s>>>(p);
    else if (codebook == 1) exl3_moe_coop_ns::exl3_moe_coop_a_kernel<3, 1, true, false><<<grid, 256, smem, s>>>(p);
    else exl3_moe_coop_ns::exl3_moe_coop_a_kernel<3, 2, true, false><<<grid, 256, smem, s>>>(p);
    return 0;
}
