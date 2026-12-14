#!/bin/bash
# host: retry a guarded phone command every 20 s until it runs (max ~40 min). usage: run_until.sh OUTFILE 'phone command'
out=$1; shift
for i in $(seq 1 120); do
  r=$(adb ${SERIAL:+-s $SERIAL} shell "sh /data/local/tmp/nvqb/guard.sh $*" 2>&1)
  if echo "$r" | grep -q '^RUN'; then echo "$r" > "$out"; echo "DONE try $i"; exit 0; fi
  sleep 20
done; echo GAVE_UP
