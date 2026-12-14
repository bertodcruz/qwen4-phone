#!/bin/bash
# After the per-group sweep: expert top-k 7/6, an output-tensor imatrix, then 2-bit heads (IQ2 needs imatrix data for output.weight).
D=/home/admin1/nord-llm/quant/dense
B=/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973
RT=/home/admin1/ogad-action/llama-bin/rt/cudart-llama-b12415-bin-ubuntu-cuda-12.8-x64
BASE=/data/nord/nord-v1d8-full.gguf
[ -n "$1" ] && tail --pid=$1 -f /dev/null
cd $D
for k in 7 6; do
  echo "$(date +%T) kld topk$k"
  ./kld40.sh $BASE topk$k --override-kv qwen4exp.expert_used_count=int:$k
  echo "topk$k $(grep -E 'Mean PPL\(Q\)  |Mean    KLD|Same top' logs/kld-topk$k.log | tr '\n' ' ')"
done
IMO=/data/nord/dense/imat-output.gguf
if [ ! -f $IMO ]; then
  echo "$(date +%T) imatrix (output tensor)"
  ./gpuwait.sh 31000
  LD_LIBRARY_PATH=$B:$RT $B/llama-imatrix -m $BASE -f /home/admin1/nord-llm/calib/calib.txt -c 512 -b 2048 -ngl 99 -t 8 \
    --chunks 150 --process-output --no-ppl -o $IMO > logs/imatrix-output.log 2>&1
  echo "imatrix exit $?"
fi
for h in iq2_xs iq2_xxs; do
  N=head-$h; M=/data/nord/dense/$N.gguf
  echo "$(date +%T) build $N"
  IM=$IMO ./mkvar.sh $N --tensor-type "^output\.weight\$=$h"
  grep -q "exit 0" logs/quant-$N.log || { echo "quant failed $N"; continue; }
  ./kld40.sh $M $N
  ./logits40.sh $M $N
  echo "$N $(grep -E 'Mean PPL\(Q\)  |Mean    KLD|Same top' logs/kld-$N.log | tr '\n' ' ')"
  rm -f $M
  python3 head_recall.py /data/nord/dense/logits-base.bin /data/nord/dense/logits-$N.bin > logs/recall-$N.txt 2>&1
done
echo "$(date +%T) post done"
