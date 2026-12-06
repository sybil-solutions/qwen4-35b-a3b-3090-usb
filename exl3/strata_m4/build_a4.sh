#!/bin/zsh
# q4speed: libstrata_exl3_a4.dylib = the default library + kernel A at 4 tiles per warp (STRATA_EXL3_A4=1 selects it)
set -e
cd ${0:A:h}
SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
host() {
  clang++ -x cuda --cuda-host-only --no-offload-new-driver --cuda-path=$HOME/cuda-12.8 -nocudalib -include cuda_runtime.h \
    -include $HOME/shim/tgcuda_launch.h -Xclang -fcuda-include-gpubinary -Xclang $2 -std=c++17 -O2 -fPIC -isystem $HOME/shim/include \
    -isystem $HOME/cuda-12.8/include -I ../torchstub -isysroot $SDK -Wno-unknown-cuda-version ${@:4} -c $1 -o $3
}
d=$(mktemp -d)
host exl3_strata_host.cu ../exl3_strata.fatbin $d/a.o -DEXL3S_HAVE_A4
host exl3_strata_a4_host.cu ../exl3_strata_a4.fatbin $d/a4.o
host exl3_strata_recon_host.cu ../exl3_strata_recon.fatbin $d/b.o
host exl3_strata_pf_host.cu ../exl3_strata_pf.fatbin $d/c.o
clang++ -shared -O2 $d/a.o $d/a4.o $d/b.o $d/c.o -o libstrata_exl3_a4.dylib -L$HOME/shim -lcudart -Wl,-rpath,$HOME/shim -isysroot $SDK
rm -rf $d
shasum -a 256 libstrata_exl3_a4.dylib
