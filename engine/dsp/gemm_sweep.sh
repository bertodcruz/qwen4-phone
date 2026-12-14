#!/system/bin/sh
# DSP alone: batched GEMM sweep. prints mode N vtcm aggregate-line
cd /data/local/tmp/q4/dsp
export ADSP_LIBRARY_PATH="/data/local/tmp/q4/dsp;/vendor/dsp/cdsp"
for m in 10 11 12; do
  for N in 1 4 8 16; do
    for V in 0 65536; do
      echo "== mode=$m N=$N vtcm=$V"
      QN=$N QVTCM=$V timeout 60 ./qhost bench $m 64 2 4096 4 2 3 | grep -E "ROUND 1|r1 t0"
    done
  done
done
