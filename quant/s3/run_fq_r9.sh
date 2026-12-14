#!/bin/bash
# Q8 stand-in of the r9 trunk for llama-perplexity, plus a swap copy for candidates; scores r9 itself (v3hi experts).
set -o pipefail
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
PY=/home/admin1/ogad-action/venv/bin/python
B=/data/nord/quant/fq-r9.gguf; C=/data/nord/quant/fq-r9c.gguf
cp /data/nord/quant/fq-A.gguf $B
OVR=/data/nord/router-e256.gguf,/data/nord/dq/d4-hc.gguf,/data/nord/dq/d-qkv-iq4.gguf OMP_NUM_THREADS=8 \
  $PY s3/mk_fq_phone.py $B 2>&1 | grep -vi warn | tail -4 || { echo "fq-r9 failed"; exit 1; }
cp $B $C
$PY nvq_to_fq.py /data/nord/quant/qwen4-experts-nvq2-v3hi.nvq $C > logs/fq-r9c.out 2>&1 || { echo "swap failed"; exit 1; }
for s in "eval:run_kld.sh" "heldout:run_kld_ho.sh" "ho2:run_kld_ho2.sh"; do
  echo "== r9 (v3hi) ${s%%:*}"
  ./${s#*:} $C r9v3hi 16 | grep -E "Mean PPL\(Q\) |Mean    KLD|Same top" || { echo "FAILED ${s%%:*}"; exit 1; }
done
