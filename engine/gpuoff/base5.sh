#!/system/bin/sh
cd /data/local/tmp/q4/gpu; for rg in "4 4" "2 8" "4 8"; do set -- $rg; KDIR=kx7 R=$1 G=$2 ./gpubench gemm i8 1 8 16 2048 0.6 | grep ^R=; done; G=4 R=4 ./gpubench gemm i8 1 8 16 2048 0.6 | grep ^R=
