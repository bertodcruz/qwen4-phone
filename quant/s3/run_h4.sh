#!/bin/bash
# h3: retrain the MTP head (guesser) from h2 s300 on the r9 trunk at 4 routed experts per token (r11 runs NORD_TOPK=4)
cd /home/admin1/nord-llm/quant; source ./gpu_wait.sh
export NORD_TOPK=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu_wait 20 "mtp h4"
/home/admin1/ogad-action/venv/bin/python s3/train_mtp_head.py /data/nord/quant/s3/mtph-h4 --steps 300 --lr 3e-5 --bsz 6 \
  --head /data/nord/nord-mtp-h2s300.gguf > logs/mtph-h4.out 2>&1
