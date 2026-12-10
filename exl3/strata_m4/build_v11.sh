#!/bin/zsh
# q4speed: build libstrata_exl3_v11.dylib (v123 champion: STRATA_EXL3_A8=4 a8w2 + STRATA_EXL3_B8=7 b8_m4_pf4
# + fused exl3_plan_rot_f32_kernel + zero-sync on-GPU prefill planner pfv6).
# Build the device fatbins first with ../build.sh <mod> for each module named below.
set -e
cd ${0:A:h}
SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
host() {
  clang++ -x cuda --cuda-host-only --no-offload-new-driver --cuda-path=$HOME/cuda-12.8 -nocudalib -include cuda_runtime.h \
    -include $HOME/shim/tgcuda_launch.h -Xclang -fcuda-include-gpubinary -Xclang $2 -std=c++17 -O2 -fPIC -isystem $HOME/shim/include \
    -isystem $HOME/cuda-12.8/include -I ../torchstub -isysroot $SDK -Wno-unknown-cuda-version ${@:4} -c $1 -o $3
}
d=$(mktemp -d)
host exl3_strata_v11_host.cu ../exl3_strata_v3.fatbin $d/main.o -DEXL3S_HAVE_A4 -DEXL3S_HAVE_A8 -DEXL3S_HAVE_A8W2 -DEXL3S_HAVE_B8
host exl3_strata_a4_host.cu ../exl3_strata_a4.fatbin $d/a4.o
host exl3_strata_a8w4_host.cu ../exl3_strata_a8w4.fatbin $d/a8w4.o
host exl3_strata_a8w2_host.cu ../exl3_strata_a8w2.fatbin $d/a8w2.o
host exl3_strata_a8w2_m4_host.cu ../exl3_strata_a8w2_m4.fatbin $d/a8w2_m4.o
host exl3_strata_a8w2_pf6_host.cu ../exl3_strata_a8w2_pf6.fatbin $d/a8w2_pf6.o
host exl3_strata_b8_host.cu ../exl3_strata_b8.fatbin $d/b8.o
host exl3_strata_b8_m4_host.cu ../exl3_strata_b8_m4.fatbin $d/b8_m4.o
host exl3_strata_b8_m4_pf4_host.cu ../exl3_strata_b8_m4_pf4.fatbin $d/b8_m4_pf4.o
host exl3_strata_b8w4_v11_host.cu ../exl3_strata_b8w4_v11.fatbin $d/b8w4.o
host exl3_strata_recon_host.cu ../exl3_strata_recon.fatbin $d/recon.o
host exl3_strata_pf_host_v7.cu ../exl3_strata_pfv6.fatbin $d/pf.o
clang++ -shared -O2 $d/*.o -o libstrata_exl3_v11.dylib -L$HOME/shim -lcudart -Wl,-rpath,$HOME/shim -isysroot $SDK
rm -rf $d
shasum -a 256 libstrata_exl3_v11.dylib
