// q4speed: kernel A of exl3_moe_coop with 4 16-column tiles per warp (256-column blocks), in its own namespace so
// one library carries it next to the default module (kernel B stays at 2 tiles).  Every column's sum is the
// default kernel's (the k split across warps and the fold cadence do not depend on the tile width).
#define MOE_COOP_WNT_OVERRIDE 4
#define exl3_moe_coop_ns exl3_moe_coop_w4
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include "vendor/exllamav3_ext/quant/exl3_moe_coop_kernel.cuh"
namespace exl3_moe_coop_ns {
template __global__ void exl3_moe_coop_a_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 1, true, false>(const MoeCoopParams);
}
