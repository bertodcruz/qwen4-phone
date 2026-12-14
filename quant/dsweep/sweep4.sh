#!/bin/bash
# usage: sweep.sh LIST   lines: NAME|GROUP=TYPE GROUP=TYPE ...   (empty spec = baseline). Results -> results4.tsv
D=/home/admin1/nord-llm/quant/dsweep; W=/data/nord/quant/dense-sweep/work.gguf
PY=/home/admin1/ogad-action/venv/bin/python
while IFS='|' read -r NAME SPEC; do
  [ -z "$NAME" ] && continue; [[ "$NAME" == \#* ]] && continue
  grep -q "^$NAME	" $D/results4.tsv 2>/dev/null && { echo "skip $NAME"; continue; }
  echo "$(date +%T) build $NAME [$SPEC]"
  OMP_NUM_THREADS=8 $PY $D/dvar.py $W $SPEC > $D/logs/build-$NAME.log 2>&1 || { echo "build failed $NAME"; tail -3 $D/logs/build-$NAME.log; continue; }
  tail -1 $D/logs/build-$NAME.log
  echo "$(date +%T) kld $NAME"
  OUT=$(/home/admin1/nord-llm/quant/dsweep/kld_ho.sh $W ds-$NAME 16 --override-kv qwen4exp.expert_used_count=int:4)
  L=/home/admin1/nord-llm/quant/logs/kldho-ds-$NAME.log
  SAME=$(grep "Same top p" $L | awk '{print $4}'); KLD=$(grep "Mean    KLD" $L | awk '{print $3}'); PPL=$(grep "Mean PPL(Q)  " $L | awk '{print $4}')
  printf "%s\t%s\t%s\t%s\t%s\n" "$NAME" "$SPEC" "$SAME" "$KLD" "$PPL" >> $D/results4.tsv
  echo "$(date +%T) $NAME same=$SAME kld=$KLD ppl=$PPL"
done < $1
echo "$(date +%T) sweep done"
