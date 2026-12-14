#!/system/bin/sh
cd /data/local/tmp/q4/gpu; for d in kx8 kx9; do for rg in "4 4" "2 8"; do set -- $rg; echo $d; KDIR=$d R=$1 G=$2 ./gpubench gemm i8 1 8 16 2048 0.6 | grep ^R=; done; done; G=4 R=4 ./gpubench gemm i8 1 8 16 2048 0.6 | grep ^R=
