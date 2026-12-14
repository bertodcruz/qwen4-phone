NDK ?= $(HOME)/Android/Sdk/ndk/30.0.16248370
CC = $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang
CF = -O3 -march=armv8.2-a+dotprod+fp16 -Wall -Wno-unused-function
all: nvqb_check nvqb_bench
nvqb_check: nvqb_check.c nvqb_kernel.c
	$(CC) $(CF) -o $@ nvqb_check.c -lm
nvqb_bench: nvqb_bench.c nvqb_kernel.c ../nord/kernels.c ../nord/quant.c ../nord/pool.c
	$(CC) $(CF) -o $@ nvqb_bench.c ../nord/kernels.c ../nord/quant.c ../nord/pool.c -lm
k.s: nvqb_check.c nvqb_kernel.c
	$(CC) $(CF) -S -o $@ nvqb_check.c
push: all
	adb $${SERIAL:+-s $$SERIAL} push nvqb_check nvqb_bench guard.sh /data/local/tmp/nvqb/
