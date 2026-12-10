// q4speed: kernel A of exl3_moe_coop with WK=8 (256 threads/block), WNT=4 (256-col blocks), MAX_BPW=3, MIN_BLOCKS=2
// 23 KiB smem -> 2 blocks/SM (164 concurrent slots on RTX 3090!)
#define MOE_COOP_WK_OVERRIDE 8
#define MOE_COOP_WNT_OVERRIDE 4
#define MOE_COOP_MAX_BPW 3
#define MOE_COOP_MIN_BLOCKS 2
#define exl3_moe_coop_ns exl3_moe_coop_a8w4
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include "exl3_moe_coop_exp.cuh"
namespace exl3_moe_coop_ns {
template __global__ void exl3_moe_coop_a_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_a_kernel<2, 1, true, false>(const MoeCoopParams);
}
