#!/system/bin/sh
# time-resolved: DSP streams in short calls, prints "T <monotonic s> <GB/s>"; CPU gemv2 runs in the middle
cd /data/local/tmp/q4
export ADSP_LIBRARY_PATH="/data/local/tmp/q4/dsp;/vendor/dsp/cdsp"
M=$1; B=$2; CT=$3; DT=$4
QREP=60 ./dsp/qhost bench $M 128 10 4096 4 $DT 3 > dsp/c2.txt &
P=$!
sleep 1.5
echo "CPU_START $(cat /proc/uptime)"
DYN=1 ./bin/gemv2 524288 0.3 $B $CT
DYN=1 ./bin/gemv2 524288 0.3 $B $CT
echo "CPU_END $(cat /proc/uptime)"
wait $P
grep "^T " dsp/c2.txt
