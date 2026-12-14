#!/bin/bash
# mix2 = near-free dense cuts (each <= ~+0.01 KLD alone) with the Q8 head, then the same model with low-bit heads
# (only output.weight re-encoded, so hidden states are identical) to measure head rescoring on the whole mix.
D=/home/admin1/nord-llm/quant/dense; cd $D
[ -n "$1" ] && tail --pid=$1 -f /dev/null
M2='attn_qkv_gate=iq4_nl;ssm_out=iq4_nl;_shexp\.weight=iq4_nl;hc_attn_up=q4_1;hc_ffn_up=q4_1;output_hc_up=q4_1;hc_attn_down_inject=iq4_nl;hc_ffn_down_inject=iq4_nl;output_hc_down=iq4_nl;attn_q\.weight=iq4_nl'
A=(); IFS=';' read -ra P <<< "$M2"; for p in "${P[@]}"; do A+=(--tensor-type "$p"); done
echo "$(date +%T) build mix2"
./mkvar.sh mix2-pre "${A[@]}"
python3 splice.py /data/nord/dense/mix2-pre.gguf /data/nord/dense/mix2.gguf 'ffn_gate_inp\.weight' Q8_0 > logs/splice-mix2.log 2>&1
rm -f /data/nord/dense/mix2-pre.gguf
python3 tsizes.py /data/nord/dense/mix2.gguf > logs/sizes-mix2.txt
./kld40.sh /data/nord/dense/mix2.gguf mix2
echo "mix2 40ch: $(grep -E 'Mean PPL\(Q\)  |Mean    KLD|Same top' logs/kld-mix2.log | tr '\n' ' ')"
./kldfull.sh /data/nord/dense/mix2.gguf mix2
echo "mix2 60ch: $(grep -E 'Mean PPL\(Q\)  |Mean    KLD|Same top' logs/kldfull-mix2.log | tr '\n' ' ')"
./logits40.sh /data/nord/dense/mix2.gguf mix2
for h in iq2_xs iq3_s iq4_nl; do
  N=mix2h-$h
  BASE=/data/nord/dense/mix2.gguf IM=/data/nord/dense/imat-output.gguf ./mkvar.sh $N "${A[@]}" --tensor-type "^output\.weight\$=$h"
  grep -q "exit 0" logs/quant-$N.log || { echo "quant failed $N"; continue; }
  echo "$N converted: $(grep -c 'MiB ->' logs/quant-$N.log) tensors"
  ./kld40.sh /data/nord/dense/$N.gguf $N
  echo "$N 40ch (no rescoring): $(grep -E 'Mean PPL\(Q\)  |Mean    KLD|Same top' logs/kld-$N.log | tr '\n' ' ')"
  ./logits40.sh /data/nord/dense/$N.gguf $N
  rm -f /data/nord/dense/$N.gguf
  python3 rescore_sim.py --ref /data/nord/q8-logits.bin /data/nord/dense/logits-mix2.bin /data/nord/dense/logits-$N.bin 0 32 64 2>/dev/null > logs/rescore-full-$N.txt
  python3 head_recall.py /data/nord/dense/logits-mix2.bin /data/nord/dense/logits-$N.bin > logs/recall-$N.txt 2>&1
  rm -f /data/nord/dense/logits-$N.bin
done
python3 rescore_sim.py --ref /data/nord/q8-logits.bin /data/nord/dense/logits-mix2.bin /data/nord/dense/logits-mix2.bin 0 2>/dev/null > logs/rescore-full-mix2-q8head.txt
rm -f /data/nord/dense/mix2.gguf
echo "$(date +%T) mix2 done"
