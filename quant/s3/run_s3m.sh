#!/bin/bash
# Stage 3m: MTP-aware experts on the r9 trunk (nord-v0-e192 + router-e256 + d4-hc + d-qkv-iq4), init v3hi (= r9 experts).
# loss = KL(student || Q8) + LAMBDA * frozen-deployed-MTP chained CE. usage: run_s3m.sh LAMBDA TAG [STEPS]
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
L=$1; TAG=$2; STEPS=${3:-300}
D=/data/nord/quant/s3; PY=/home/admin1/ogad-action/venv/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R9="--trunk /data/nord/nord-v0-e192.gguf --overrides /data/nord/router-e256.gguf,/data/nord/dq/d4-hc.gguf,/data/nord/dq/d-qkv-iq4.gguf"
gpu_wait 32 "s3m $TAG"
$PY s3/train_kd.py /data/nord/quant/qwen4-experts-nvq2-v3hi.nvq /data/nord/quant/qwen4-experts-nvq2-$TAG.nvq $R9 \
  --mtp-weight $L --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin \
  --steps $STEPS --lr 5e-4 --val-chunks 8 --val-every 50 --log logs/s3m-$TAG.jsonl > logs/s3m-$TAG.out 2>&1
grep -q '"event": "done"' logs/s3m-$TAG.out && echo "$TAG done" || { echo "$TAG train failed"; tail -n 5 logs/s3m-$TAG.out; exit 1; }
