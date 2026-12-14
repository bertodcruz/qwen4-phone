#!/bin/bash
# (1) v3a experts on the live dense trunk (fq-GL), scored.  (2) v3gl: v1 experts retrained on the frozen live trunk, 400 steps, scored.
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
D=/data/nord/quant/s3; PY=/home/admin1/ogad-action/venv/bin/python
TR=/data/nord/quant/fq-v3agl.gguf               # own copy of the live trunk; dense identical, experts swapped to v3a
cp /data/nord/dq/fq-GL.gguf $TR && echo "COPY_DONE"
gpu_wait 6 "fq v3agl"
$PY nvq_to_fq.py /data/nord/quant/qwen4-experts-nvq2-v3a.nvq $TR > logs/fq-v3agl.out 2>&1 || { echo "fq v3agl failed"; exit 1; }
( echo "== v3agl eval";    ./run_kld.sh     $TR v3agl 16
  echo "== v3agl heldout"; ./run_kld_ho.sh  $TR v3agl 16
  echo "== v3agl ho2";     ./run_kld_ho2.sh $TR v3agl 16 ) &
gpu_wait 30 "stage3 GL train"
OUT=/data/nord/quant/qwen4-experts-nvq2-v3gl.nvq
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY s3/train_kd.py \
  /data/nord/quant/qwen4-experts-nvq2.nvq $OUT --trunk $TR --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin \
  --steps 400 --lr 1e-3 --val-chunks 8 --val-every 100 --log logs/s3gl.jsonl > logs/s3gl.out 2>&1
wait
grep -q '"event": "done"' logs/s3gl.out || { echo "train failed"; command tail -n 5 logs/s3gl.out; exit 1; }
cp $TR /data/nord/quant/fq-v3gl.gguf
gpu_wait 6 "fq v3gl"
$PY nvq_to_fq.py $OUT /data/nord/quant/fq-v3gl.gguf > logs/fq-v3gl.out 2>&1 || { echo "fq v3gl failed"; exit 1; }
echo "== v3gl eval";    ./run_kld.sh     /data/nord/quant/fq-v3gl.gguf v3gl 16
echo "== v3gl heldout"; ./run_kld_ho.sh  /data/nord/quant/fq-v3gl.gguf v3gl 16
echo "== v3gl ho2";     ./run_kld_ho2.sh /data/nord/quant/fq-v3gl.gguf v3gl 16
