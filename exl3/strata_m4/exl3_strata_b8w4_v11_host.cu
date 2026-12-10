#define MOE_COOP_WK_OVERRIDE 8
#define MOE_COOP_WNT_OVERRIDE 4
#define MOE_COOP_MAX_BPW 3
#define exl3_moe_coop_ns exl3_moe_coop_b8w4
#include <cuda_fp16.h>
#include <cstdint>
#include "../vendor/exllamav3_ext/quant/exl3_moe_coop.cuh"
namespace exl3_moe_coop_ns {
template <int bits, int cb, bool WIDE, bool HALF> __global__ void exl3_moe_coop_b_kernel(const MoeCoopParams) {}
template __global__ void exl3_moe_coop_b_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<2, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<2, 1, true, false>(const MoeCoopParams);
}
extern "C" int exl3s_b8w4_v11_launch(int bits, int codebook, int slots, int H, int ks, const MoeCoopParams* pp, cudaStream_t s) {
    const MoeCoopParams p = *pp;
    const int grid = slots * (H / 256) * ks;
    // sh_part aliased onto sh_red: 8*8*64*4 + 8*(4*24)*4 = 19,456 B (3 blk/SM = 58.4 KB < 64 KB!)
    constexpr int smem = 8 * 8 * 64 * 4 + 8 * (4 * 24) * 4;
    if (bits == 2 && codebook == 1) exl3_moe_coop_ns::exl3_moe_coop_b_kernel<2, 1, true, false><<<grid, 256, smem, s>>>(p);
    else if (bits == 2) exl3_moe_coop_ns::exl3_moe_coop_b_kernel<2, 2, true, false><<<grid, 256, smem, s>>>(p);
    else if (codebook == 1) exl3_moe_coop_ns::exl3_moe_coop_b_kernel<3, 1, true, false><<<grid, 256, smem, s>>>(p);
    else exl3_moe_coop_ns::exl3_moe_coop_b_kernel<3, 2, true, false><<<grid, 256, smem, s>>>(p);
    return 0;
}
