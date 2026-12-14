#!/bin/bash
# h4L: long run (2000 steps, lr 5e-5) from h4 s300 at 4 experts
cd /home/admin1/nord-llm/quant; source ./gpu_wait.sh
export NORD_TOPK=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu_wait 20 "mtp h4"
/home/admin1/ogad-action/venv/bin/python s3/train_mtp_head.py /data/nord/quant/s3/mtph-h4L --steps 2000 --lr 5e-5 --val-every 250 --bsz 6 \
  --head /data/nord/nord-mtp-h4s300.gguf > logs/mtph-h4L.out 2>&1
