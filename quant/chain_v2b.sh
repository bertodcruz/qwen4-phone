#!/bin/bash
# after the code+chat capture: stage 1 on the mixed capture (v1 -> v2b), then eval + held-out KLD
cd /home/admin1/nord-llm/quant
until grep -q "Exit status" /data/nord/quant/cap/codechat.log 2>/dev/null; do sleep 30; done
grep -q "Exit status: 0" /data/nord/quant/cap/codechat.log || { echo "capture failed"; exit 1; }
cp /data/nord/quant/fq-A.gguf /data/nord/quant/fq-v2b.gguf
source /home/admin1/nord-llm/quant/gpu_wait.sh; gpu_wait 26 "stage1 v2b"   # >= 20 GB must stay free
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python nvq_gptq.py \
  /data/nord/quant/qwen4-experts-nvq2.nvq /data/nord/quant/qwen4-experts-nvq2-v2b.nvq \
  --cap /data/nord/quant/cap/codechat,/data/nord/quant/cap/teacher --fq /data/nord/quant/fq-v2b.gguf \
  --log logs/stage1b.jsonl > logs/stage1b.out 2>&1
grep -q '"done": true' logs/stage1b.out || { echo "stage1b failed"; command tail -n 5 logs/stage1b.out; exit 1; }
echo "== eval"; ./run_kld.sh /data/nord/quant/fq-v2b.gguf stage1b-v2b 24
echo "== heldout"; ./run_kld_ho.sh /data/nord/quant/fq-v2b.gguf v2b 24
