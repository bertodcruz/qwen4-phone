#!/bin/bash
# h3b: guesser for 3 experts per token, from h4 s300
cd /home/admin1/nord-llm/quant; source ./gpu_wait.sh
export NORD_TOPK=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu_wait 20 "mtp h4"
/home/admin1/ogad-action/venv/bin/python s3/train_mtp_head.py /data/nord/quant/s3/mtph-h3b --steps 300 --lr 3e-5 --bsz 6 \
  --head /data/nord/nord-mtp-h4s300.gguf > logs/mtph-h3b.out 2>&1
