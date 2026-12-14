#!/system/bin/sh
cd /data/local/tmp/q4/gpu; d=$1; shift; for rg in "$@"; do R=${rg%x*}; G=${rg#*x}; echo "$d R$R G$G"; KDIR=$d R=$R G=$G ./gpubench gemm i8 1 8 16 2048 0.5 | grep ^R=; done
