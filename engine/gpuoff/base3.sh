#!/system/bin/sh
cd /data/local/tmp/q4/gpu; for k in kx3 kx4 kx5; do echo $k; KDIR=$k G=4 R=4 ./gpubench gemm i8 1 8 16 2048 0.7 | grep ^R=; done
