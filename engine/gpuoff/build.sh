#!/bin/sh
# build + push: ./build.sh   (eng/ = read-only snapshot of the engine's kernels/pool for the CPU side of the bench)
set -e; cd "$(dirname "$0")"
NDK=~/Android/Sdk/ndk/30.0.16248370/toolchains/llvm/prebuilt/linux-x86_64/bin
CC="$NDK/aarch64-linux-android29-clang -O3 -march=armv8.2-a+dotprod+fp16 -Wall -Wno-unused-function -Wno-deprecated-declarations -I../gpu/third_party/OpenCL-Headers -Ieng -I."
$CC -o bench bench.c gpuoff.c eng/kernels.c eng/pool.c eng/quant.c eng/gguf.c -ldl -lm
adb ${SERIAL:+-s $SERIAL} push bench /data/local/tmp/q4/gpuoff/ >/dev/null
