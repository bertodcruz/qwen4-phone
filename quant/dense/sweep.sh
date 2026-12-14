#!/bin/bash
# One-group-at-a-time sensitivity sweep. Each line: NAME|override(s) separated by ';'
# Runs sequentially: build variant -> KLD on 40 chunks -> (head variants: also logits for top-k recall) -> delete gguf.
D=/home/admin1/nord-llm/quant/dense
LIST=${1:-$D/sweep.list}
while IFS='|' read -r NAME OVR; do
  [ -z "$NAME" ] && continue; [[ "$NAME" == \#* ]] && continue
  if [ -f $D/logs/kld-$NAME.log ] && grep -q "Mean    KLD" $D/logs/kld-$NAME.log; then echo "skip $NAME"; continue; fi
  M=/data/nord/dense/$NAME.gguf
  echo "$(date +%T) build $NAME"
  if [[ "$OVR" == SPLICE:* ]]; then
    IFS=':' read -r _ RX QT <<< "$OVR"
    python3 $D/splice.py /data/nord/nord-v1d8-full.gguf $M "$RX" $QT > $D/logs/quant-$NAME.log 2>&1
  else
    ARGS=(); IFS=';' read -ra PARTS <<< "$OVR"; for p in "${PARTS[@]}"; do ARGS+=(--tensor-type "$p"); done
    $D/mkvar.sh $NAME "${ARGS[@]}"
    grep -q "exit 0" $D/logs/quant-$NAME.log || { echo "quant failed $NAME"; rm -f $M; continue; }
  fi
  echo "$(date +%T) kld $NAME"
  $D/kld40.sh $M $NAME
  if [[ "$NAME" == head-* ]]; then echo "$(date +%T) logits $NAME"; $D/logits40.sh $M $NAME; fi
  grep -E "Mean    KLD|Same top|Mean PPL\(Q\)  " $D/logs/kld-$NAME.log | tr '\n' ' '; echo
  rm -f $M
done < $LIST
echo "$(date +%T) sweep done"
