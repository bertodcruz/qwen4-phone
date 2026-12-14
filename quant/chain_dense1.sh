#!/bin/bash
# after the v2b KLDs: NVQ2 dense attn_qkv_gate (kernel proof) on top of v1 experts, then eval + held-out KLD.
# Ends by writing logs/gpu-handoff-1.flag as a done marker (GPU is shared by the free-memory rule in gpu_wait.sh).
cd /home/admin1/nord-llm/quant
trap 'date +%T > logs/gpu-handoff-1.flag' EXIT
until grep -q "^exit" logs/kldho-v2b.log 2>/dev/null || grep -q "failed" logs/chain_v2b.out 2>/dev/null; do sleep 20; done
cp /data/nord/quant/fq-A.gguf /data/nord/quant/fq-d1.gguf
source /home/admin1/nord-llm/quant/gpu_wait.sh; gpu_wait 10 "dense qkv_gate encode"   # >= 20 GB must stay free
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python nvq_dense.py \
  /data/nord/quant/qwen4-dense-qkvgate-nvq2-d1.nvq --match attn_qkv_gate --fq /data/nord/quant/fq-d1.gguf \
  --log logs/dense1.jsonl > logs/dense1.out 2>&1
grep -q '"done": true' logs/dense1.out || { echo "dense1 failed"; command tail -n 5 logs/dense1.out; exit 1; }
command tail -n 1 logs/dense1.out
echo "== eval"; ./run_kld.sh /data/nord/quant/fq-d1.gguf d1 16
echo "== heldout"; ./run_kld_ho.sh /data/nord/quant/fq-d1.gguf d1 16
