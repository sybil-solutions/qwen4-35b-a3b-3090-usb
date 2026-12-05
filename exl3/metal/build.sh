#!/bin/bash
# Build libexl3metal.dylib on the driver Mac (the mini's CLT SDK cannot link ObjC / has no metal compiler); copy to the mini afterwards.
set -e
cd "$(dirname "$0")"
xcrun -sdk macosx metal -std=metal3.1 -O2 -fno-fast-math -ffp-contract=off -mmacosx-version-min=14.0 -c exl3_metal.metal -o exl3_metal.air
xcrun -sdk macosx metallib exl3_metal.air -o exl3_metal.metallib
xxd -i exl3_metal.metallib | sed 's/exl3_metal_metallib/exl3_metallib/g; s/^unsigned char/static const unsigned char/; s/^unsigned int/static const unsigned int/' > exl3_metallib.h
clang++ -O2 -std=c++17 -fobjc-arc -fPIC -arch arm64 -mmacosx-version-min=14.0 -dynamiclib -install_name @rpath/libexl3metal.dylib \
  -framework Foundation -framework Metal -o libexl3metal.dylib exl3_metal.mm
echo built $(pwd)/libexl3metal.dylib
