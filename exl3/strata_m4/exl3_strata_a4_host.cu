// q4speed: host stubs of ../exl3_strata_a4.fatbin (kernel A at 4 tiles per warp, namespace exl3_moe_coop_w4).
#define MOE_COOP_WNT_OVERRIDE 4
#define exl3_moe_coop_ns exl3_moe_coop_w4
#include <cuda_fp16.h>
#include <cstdint>
#include "../vendor/exllamav3_ext/quant/exl3_moe_coop.cuh"
static_assert(sizeof(MoeCoopParams) == 344, "MoeCoopParams size");
namespace exl3_moe_coop_ns {
template <int bits, int cb, bool WIDE, bool HALF> __global__ void exl3_moe_coop_a_kernel(const MoeCoopParams) {}
template __global__ void exl3_moe_coop_a_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 1, true, false>(const MoeCoopParams);
}
// kernel A over rows*topk slots at 256 columns a block; the grid counts the 256-column groups (I / 256)
extern "C" int exl3s_a4_launch(int bits, int codebook, int slots, int I, int ks, int H, const MoeCoopParams* pp, cudaStream_t s) {
    const MoeCoopParams p = *pp;
    const int grid = slots * 2 * (I / (4 * MOE_COOP_COLS)) * ks;
    const int smem = H * 2 + 16 * 8 * MOE_COOP_COLS * 4 + 16 * (MOE_COOP_WNT * 64) * 4;
    if (bits == 2 && codebook == 1) exl3_moe_coop_ns::exl3_moe_coop_a_kernel<2, 1, true, false><<<grid, 512, smem, s>>>(p);
    else if (bits == 2) exl3_moe_coop_ns::exl3_moe_coop_a_kernel<2, 2, true, false><<<grid, 512, smem, s>>>(p);
    else if (codebook == 1) exl3_moe_coop_ns::exl3_moe_coop_a_kernel<3, 1, true, false><<<grid, 512, smem, s>>>(p);
    else exl3_moe_coop_ns::exl3_moe_coop_a_kernel<3, 2, true, false><<<grid, 512, smem, s>>>(p);
    return 0;
}
