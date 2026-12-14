#!/bin/bash
# Build the cDSP skel with upstream (CodeLinaro) Hexagon clang, and the
# Android host driver with the NDK. No Hexagon SDK.
set -e
D=$(cd "$(dirname "$0")" && pwd)
TC=$(ls -d "$D"/dl/tc/*/x86_64-linux-gnu 2>/dev/null || ls -d "$D"/dl/tc/* | head -1)
CLANG=$(find "$D/dl/tc" -name clang -type f -o -name clang -type l | grep /bin/clang | head -1)
LLD=$(dirname "$CLANG")/ld.lld
NDK=~/Android/Sdk/ndk/30.0.16248370/toolchains/llvm/prebuilt/linux-x86_64/bin
mkdir -p "$D/out"
"$CLANG" --target=hexagon-unknown-none-elf -mcpu=hexagonv66 -mhvx -mhvx-length=128b \
  -O3 -fPIC -G0 -ffreestanding -fno-builtin -Wall -c "$D/skel/qdsp_skel.c" -o "$D/out/qdsp_skel.o"
"$LLD" -m hexagonelf -shared -Bsymbolic -z norelro --hash-style=sysv --no-rosegment -z max-page-size=4096 -z nognustack -z separate-loadable-segments \
  -soname libqdsp_skel.so -o "$D/out/libqdsp_skel.so" "$D/out/qdsp_skel.o"
"$NDK/aarch64-linux-android30-clang" -O2 -Wall -o "$D/out/qhost" "$D/host/qhost.c" -ldl
echo built: "$D/out/libqdsp_skel.so" "$D/out/qhost"
