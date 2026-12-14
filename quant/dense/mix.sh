#!/bin/bash
# usage: mix.sh NAME "ovr1;ovr2;..." [full] [logits]
# Build a combined dense mix from the dense-Q8 + IQ3-experts base, router (ffn_gate_inp) re-encoded F32 -> Q8_0,
# then KLD on the 40-chunk subset; "full" also runs all 60 chunks; "logits" also writes the 40-chunk logits.
D=/home/admin1/nord-llm/quant/dense
N=$1; OVR=$2; shift 2
cd $D
A=(); IFS=';' read -ra P <<< "$OVR"; for p in "${P[@]}"; do A+=(--tensor-type "$p"); done
echo "$(date +%T) build $N"
./mkvar.sh $N-pre "${A[@]}"
grep -q "exit 0" logs/quant-$N-pre.log || { echo "quant failed $N"; exit 1; }
python3 splice.py /data/nord/dense/$N-pre.gguf /data/nord/dense/$N.gguf 'ffn_gate_inp\.weight' Q8_0 > logs/splice-$N.log 2>&1 || { echo "splice failed $N"; exit 1; }
rm -f /data/nord/dense/$N-pre.gguf
python3 tsizes.py /data/nord/dense/$N.gguf > logs/sizes-$N.txt
echo "$(date +%T) kld $N"
./kld40.sh /data/nord/dense/$N.gguf $N
echo "$N 40ch: $(grep -E 'Mean PPL\(Q\)  |Mean    KLD|Same top' logs/kld-$N.log | tr '\n' ' ')"
for opt in "$@"; do
  if [ "$opt" == full ]; then ./kldfull.sh /data/nord/dense/$N.gguf $N
    echo "$N 60ch: $(grep -E 'Mean PPL\(Q\)  |Mean    KLD|Same top' logs/kldfull-$N.log | tr '\n' ' ')"; fi
  if [ "$opt" == logits ]; then ./logits40.sh /data/nord/dense/$N.gguf $N; fi
done
rm -f /data/nord/dense/$N.gguf
echo "$(date +%T) done $N"
