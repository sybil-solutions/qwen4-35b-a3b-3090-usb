#define MOE_COOP_WK_OVERRIDE 8
#define MOE_COOP_WNT_OVERRIDE 2
#define MOE_COOP_MAX_BPW 3
#define MOE_COOP_PF_OVERRIDE 4
#define MOE_COOP_MIN_BLOCKS 4
#define exl3_moe_coop_ns exl3_moe_coop_b8_m4_pf4
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include "exl3_moe_coop_v11.cuh"
namespace exl3_moe_coop_ns {
template __global__ void exl3_moe_coop_b_kernel<3, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<2, 2, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<3, 1, true, false>(const MoeCoopParams);
template __global__ void exl3_moe_coop_b_kernel<2, 1, true, false>(const MoeCoopParams);
}
