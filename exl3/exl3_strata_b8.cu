// q4speed: kernel B of exl3_moe_coop with WK=8 (256 threads/block), WNT=2 (128-col blocks), MAX_BPW=3, MIN_BLOCKS=3
// in namespace exl3_moe_coop_b8. Bitwise hash-identical to default kernel B, ~23% faster on RTX 3090.
#define MOE_COOP_WK_OVERRIDE 8
#define MOE_COOP_WNT_OVERRIDE 2
#define MOE_COOP_MAX_BPW 3
#define MOE_COOP_MIN_BLOCKS 3
#define exl3_moe_coop_ns exl3_moe_coop_b8
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include "exl3_moe_coop_exp.cuh"
namespace exl3_moe_coop_ns {
template __global__ void exl3_moe_coop_b_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<2, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<2, 1, true, false>(const MoeCoopParams);
}
