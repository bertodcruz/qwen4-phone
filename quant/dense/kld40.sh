#!/bin/bash
# usage: kld40.sh MODEL.gguf NAME
# KLD vs full-Q8 logits (/data/nord/q8-logits.bin) on the FIRST 40 chunks of eval.txt (n_ctx 512) -- the fixed sweep subset.
# Whole model on the GPU (same config for every variant); waits for free VRAM on the shared GPU and retries on OOM.
B=/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973
RT=/home/admin1/ogad-action/llama-bin/rt/cudart-llama-b12415-bin-ubuntu-cuda-12.8-x64
L=/home/admin1/nord-llm/quant/dense/logs/kld-$2.log
for TRY in 1 2 3 4 5 6 7 8; do
  /home/admin1/nord-llm/quant/dense/gpuwait.sh 31000
  LD_LIBRARY_PATH=$B:$RT $B/llama-perplexity -m $1 -f /home/admin1/nord-llm/calib/eval.txt -c 512 -b 2048 -t 8 -ngl 99 --chunks 40 \
    --kl-divergence-base /data/nord/q8-logits.bin --kl-divergence "${@:3}" > $L 2>&1
  echo "exit $?" >> $L
  grep -q "out of memory\|failed to load model" $L || break
  echo "$(date +%T) OOM $2, retry $TRY"
done
