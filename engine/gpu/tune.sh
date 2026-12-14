#!/system/bin/sh
# tune.sh <fmt> [MB]: sweep (G,R) tiles for N=1,4,8,16 with 0.1 s each; prints every result (grep/sort later)
cd /data/local/tmp/q4/gpu
F=$1; MB=${2:-16}
for N in 1 4 8 16; do
  for gr in "1 1" "1 2" "1 4" "1 8" "2 2" "2 4" "2 8" "4 1" "4 2" "4 4" "8 1" "8 2" "16 1"; do
    set -- $gr; [ $1 -gt $N ] && continue
    G=$1 R=$2 ./gpubench gemm $F 1 $N $MB 2048 0.1 2>/dev/null | grep "^R="
  done
done
