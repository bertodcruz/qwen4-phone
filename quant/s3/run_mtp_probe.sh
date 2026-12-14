#!/bin/bash
# Does the frozen-MTP chain metric rank v1 > v3a on the phone trunk, like the real-engine harness (2.728 vs 2.664)?
# Phone trunk = nord-v0-e192 dense + router-e256 routers + dense-t-qkv (Q4S) qkv. Then a 6-step smoke with the MTP term.
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
D=/data/nord/quant/s3; SP=${GATE_DIR:-$HOME/nord-gate}
PY=/home/admin1/ogad-action/venv/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PH="--trunk /data/nord/nord-v0-e192.gguf --overrides /data/nord/router-e256.gguf,/data/nord/dense-t-qkv.gguf"
for E in v1:/data/nord/quant/qwen4-experts-nvq2.nvq v3a:/data/nord/quant/qwen4-experts-nvq2-v3a.nvq; do
  n=${E%%:*}; p=${E#*:}; gpu_wait 30 "mtp probe $n"; echo "== phone trunk + $n"
  $PY s3/train_kd.py $p $SP/probe.nvq $PH --mtp-weight 0.1 --data $D/kd-codechat.bin --steps 0 --val-chunks 4 2>&1 \
    | grep -E '"val"|override|Error|error' | cut -c1-250
done
gpu_wait 32 "mtp smoke"; echo "== smoke 6 steps (phone trunk, v1 init)"
$PY s3/train_kd.py /data/nord/quant/qwen4-experts-nvq2.nvq $SP/probe.nvq $PH --mtp-weight 0.1 --data $D/kd-codechat.bin \
  --steps 6 --val-chunks 2 --val-every 100 2>&1 | grep -E 'event|Error|error' | cut -c1-300
