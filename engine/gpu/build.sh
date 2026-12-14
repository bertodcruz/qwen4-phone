#!/bin/sh
# build + push: ./build.sh
set -e; cd "$(dirname "$0")"
NDK=~/Android/Sdk/ndk/30.0.16248370/toolchains/llvm/prebuilt/linux-x86_64/bin
$NDK/aarch64-linux-android29-clang -O2 -march=armv8.2-a+dotprod+fp16 -Wno-deprecated-declarations -Ithird_party/OpenCL-Headers -o gpubench gpubench.c -ldl -lm
adb ${SERIAL:+-s $SERIAL} push gpubench gemm.cl kt kt2 kt3 conc.sh tune.sh /data/local/tmp/q4/gpu/ >/dev/null
