#!/system/bin/sh
# concurrent CPU (gemv2) + DSP (qhost) bandwidth run
# usage: conc.sh <dspmode> <bits> <cputhreads> <dspthreads> <dspiters>
cd /data/local/tmp/q4
export ADSP_LIBRARY_PATH="/data/local/tmp/q4/dsp;/vendor/dsp/cdsp"
M=$1; B=$2; CT=$3; DT=$4; IT=$5
echo "--- CPU alone"; DYN=1 ./bin/gemv2 524288 0.3 $B $CT
echo "--- DSP alone"; ./dsp/qhost bench $M 128 $((IT/4)) 4096 4 $DT 3 | grep "ROUND 1"
echo "--- together"
./dsp/qhost bench $M 128 $IT 4096 4 $DT 3 > /data/local/tmp/q4/dsp/conc_dsp.txt &
P=$!
sleep 1.2
DYN=1 ./bin/gemv2 524288 0.3 $B $CT
DYN=1 ./bin/gemv2 524288 0.3 $B $CT
wait $P
grep -E "ROUND 1|r1 t" /data/local/tmp/q4/dsp/conc_dsp.txt
