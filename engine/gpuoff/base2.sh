#!/system/bin/sh
cd /data/local/tmp/q4/gpu && G=4 R=4 ./gpubench gemm i8 1 8 16 2048 1.0 | grep ^R=; KDIR=kx2 G=4 R=4 ./gpubench gemm i8 1 8 16 2048 1.0 | grep ^R=
