#!/bin/bash
# MTP acceptance metric with the phone pth rule (draft.c mt_draft), 96 windows split code/chat/other, on the phone trunk.
# Must reproduce the real-engine harness: v1 > v3a overall, chat drop for v3a/v3hi. v1 twice to measure noise.
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
D=/data/nord/quant/s3; SP=${GATE_DIR:-$HOME/nord-gate}
PY=/home/admin1/ogad-action/venv/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PH="--trunk /data/nord/nord-v0-e192.gguf --overrides /data/nord/router-e256.gguf,/data/nord/dense-t-qkv.gguf"
for E in v1:/data/nord/quant/qwen4-experts-nvq2.nvq v3a:/data/nord/quant/qwen4-experts-nvq2-v3a.nvq \
         v1b:/data/nord/quant/qwen4-experts-nvq2.nvq v3hi:/data/nord/quant/qwen4-experts-nvq2-v3hi.nvq; do
  n=${E%%:*}; p=${E#*:}; gpu_wait 30 "mtp probe2 $n"; echo "== phone trunk + $n"
  $PY s3/train_kd.py $p $SP/probe.nvq $PH --mtp-weight 0.1 --data $D/kd-codechat.bin --steps 0 --val-chunks 2 2>&1 \
    | grep -E '"val"|Error|error' | sed 's/.*"val_ppl"/  "val_ppl"/' | cut -c1-360
done
