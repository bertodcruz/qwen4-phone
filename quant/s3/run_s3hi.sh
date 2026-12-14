#!/bin/bash
# Stage 3 HI candidate: v1 experts retrained end-to-end on the HI dense trunk (engine agent's fq-GLHi, frozen).
# Baselines first: live trunk fq-GL and HI trunk fq-GLHi, both with v1 experts.
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
D=/data/nord/quant/s3
HI=/data/nord/dq/fq-GLHi.gguf; GL=/data/nord/dq/fq-GL.gguf
OUT=/data/nord/quant/qwen4-experts-nvq2-v3hi.nvq
until grep -q "total time" /data/nord/dq/fq-GLHi.qlog 2>/dev/null; do sleep 60; done
until [ -f $GL ] && ! pgrep -f "[l]lama-quantize.*fq-GL.gguf" >/dev/null; do sleep 60; done
for f in GL:$GL HI:$HI; do n=${f%%:*}; p=${f#*:}
  echo "== base $n eval";    ./run_kld.sh     $p base$n 16
  echo "== base $n heldout"; ./run_kld_ho.sh  $p base$n 16
  echo "== base $n ho2";     ./run_kld_ho2.sh $p base$n 16
done
while pgrep -f "[t]rain_kd.py" >/dev/null; do sleep 60; done           # one training job at a time
gpu_wait 30 "stage3 HI train"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python s3/train_kd.py \
  /data/nord/quant/qwen4-experts-nvq2.nvq $OUT --trunk $HI --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin \
  --steps 600 --lr 1e-3 --val-chunks 8 --val-every 100 --log logs/s3hi.jsonl > logs/s3hi.out 2>&1
grep -q '"event": "done"' logs/s3hi.out || { echo "train failed"; command tail -n 5 logs/s3hi.out; exit 1; }
cp $HI /data/nord/quant/fq-v3hi.gguf
gpu_wait 6 "fq v3hi"
/home/admin1/ogad-action/venv/bin/python nvq_to_fq.py $OUT /data/nord/quant/fq-v3hi.gguf > logs/fq-v3hi.out 2>&1 || { echo "fq failed"; exit 1; }
echo "== v3hi eval";    ./run_kld.sh     /data/nord/quant/fq-v3hi.gguf v3hi 16
echo "== v3hi heldout"; ./run_kld_ho.sh  /data/nord/quant/fq-v3hi.gguf v3hi 16
echo "== v3hi ho2";     ./run_kld_ho2.sh /data/nord/quant/fq-v3hi.gguf v3hi 16
