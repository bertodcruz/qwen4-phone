#!/bin/bash
# Stage 1 shrink sweep on sample layers: calib-val vs unrelated-text (genval) MoE error, v1 vs re-encode. No fq written.
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
CAP=/data/nord/quant/cap/codechat,/data/nord/quant/cap/gencal,/data/nord/quant/cap/teacher
S=${GATE_DIR:-$HOME/nord-gate}
for a in 0 0.5 0.9; do
  gpu_wait 26 "sweep shrink $a"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python nvq_gptq.py \
    /data/nord/quant/qwen4-experts-nvq2.nvq $S/sweep-$a.nvq --cap $CAP --gen-cap /data/nord/quant/cap/genval \
    --layers 5,20,35 --shrink $a 2>&1 | grep -E '"val_|Traceback|Error' | sed "s/^/shrink=$a /"
  rm -f $S/sweep-$a.nvq
done
