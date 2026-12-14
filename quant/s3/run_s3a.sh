#!/bin/bash
# Stage 3a: experts-only end-to-end KL from v1 (Q8 trunk), then fake-quant gguf and the three gates.
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
D=/data/nord/quant/s3
OUT=/data/nord/quant/qwen4-experts-nvq2-v3a.nvq
gpu_wait 30 "stage3a train"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python s3/train_kd.py \
  /data/nord/quant/qwen4-experts-nvq2.nvq $OUT --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin \
  --steps 600 --lr 1e-3 --val-chunks 8 --val-every 100 --log logs/s3a.jsonl > logs/s3a.out 2>&1
grep -q '"event": "done"' logs/s3a.out || { echo "train failed"; command tail -n 5 logs/s3a.out; exit 1; }
cp /data/nord/quant/fq-A.gguf /data/nord/quant/fq-v3a.gguf
gpu_wait 6 "fq v3a"
/home/admin1/ogad-action/venv/bin/python nvq_to_fq.py $OUT /data/nord/quant/fq-v3a.gguf > logs/fq-v3a.out 2>&1 || { echo "fq failed"; exit 1; }
echo "== eval";     ./run_kld.sh     /data/nord/quant/fq-v3a.gguf v3a 16
echo "== heldout";  ./run_kld_ho.sh  /data/nord/quant/fq-v3a.gguf v3a 16
echo "== ho2";      ./run_kld_ho2.sh /data/nord/quant/fq-v3a.gguf v3a 16
