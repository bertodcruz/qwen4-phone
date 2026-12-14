#!/bin/bash
# h6: 4-expert guesser retrain from h4s300 on the old shards + new thinking-off rows (shards-nothink2, train only).
# Waits for gen2 to finish, stops its Q8 server, converts, trains.
T=/data/nord/mtp-tune
until grep -q "gen done" $T/logs/gen2.out; do sleep 60; done
kill $(cat $T/server-gen2.pid) 2>/dev/null; sleep 20
python3 $T/scripts/conv_nothink.py
cd /home/admin1/nord-llm/quant; source ./gpu_wait.sh
export NORD_TOPK=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MTP_EXTRA_SHARDS=$T/shards-nothink2
gpu_wait 20 "mtp h6"
echo "train start $(date +%T)"
/home/admin1/ogad-action/venv/bin/python s3/train_mtp_head.py /data/nord/quant/s3/mtph-h6 --steps 1200 --lr 3e-5 --bsz 6 \
  --val-every 100 --head /data/nord/nord-mtp-h4s300.gguf > logs/mtph-h6.out 2>&1
echo "train done $(date +%T)"
