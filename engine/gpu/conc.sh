#!/system/bin/sh
# conc.sh <fmt> <N> <G> <R> [MB]: CPU gemv2 alone, GPU alone, then both at once
# (GPU prints time-resolved "T <monotonic s> <GB/s>" lines; CPU window is stamped with /proc/uptime, same clock)
cd /data/local/tmp/q4/gpu
F=$1; N=$2; GG=$3; RR=$4; MB=${5:-64}
echo "== CPU alone"; (cd .. && DYN=1 ./bin/gemv2 524288 0.3 4 8)
echo "== GPU alone"; G=$GG R=$RR ./gpubench gemm $F 1 $N $MB 2048 1.5 | grep "^R="
echo "== both"
G=$GG R=$RR TSER=1 ./gpubench gemm $F 1 $N $MB 2048 6 > conc_gpu.txt &
P=$!
sleep 1.5
echo "CPU_START $(cut -d' ' -f1 /proc/uptime)"
(cd .. && DYN=1 ./bin/gemv2 524288 0.3 4 8 && DYN=1 ./bin/gemv2 524288 0.3 4 8)
echo "CPU_END $(cut -d' ' -f1 /proc/uptime)"
wait $P
cat conc_gpu.txt
