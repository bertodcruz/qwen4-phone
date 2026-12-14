#!/bin/bash
# One server at a time; each freed right after its bench. Priority: block 8, block 16, then MTP, incoai.
cd /data/nord/spec/dflash
D=/data/nord/drafters
run() {  # label draft type nmax_server bench_nmaxes...
  label=$1; draft=$2; type=$3; nsrv=$4; shift 4
  ./serve.sh "$draft" "$type" "$nsrv" "server-$label.log" &
  spid=$!
  until grep -qE "listening on|exiting|Aborted|terminate" "server-$label.log"; do sleep 3; done
  if grep -q "listening on" "server-$label.log"; then
    echo "== $label up, VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    python3 bench.py 8611 "$label" 192 "$@" > "bench-$label.out" 2>&1
    grep summary "bench-$label.out"
  else
    echo "== $label FAILED to start"; tail -5 "server-$label.log"
  fi
  kill $spid; wait $spid 2>/dev/null
  echo "== $label server stopped"
}
run radix-q8 $D/unsloth/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf draft-dflash2 7 7
run radix-q8-bs16 $D/dflash2-radix-Q8_0-bs16.gguf draft-dflash2 15 15
run mtp-new $D/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf draft-mtp 3 3
run incoai-q8 $D/dflash2-incoai-Q8_0.gguf draft-dflash2 7 7
run radix-q8 $D/unsloth/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf draft-dflash2 7 3
echo ALL_DONE
