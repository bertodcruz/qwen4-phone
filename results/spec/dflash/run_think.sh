#!/bin/bash
# Trimmed set: 8 prompts (2 per task), 96 tokens, one server at a time, freed after each run.
# Experts on CPU: 12 layers if >= 30 GB VRAM free at start, else 40.
cd /data/nord/spec/dflash
export PROMPTS=/data/nord/spec/dflash/prompts8think.json
D=/data/nord/drafters
run() {  # label draft type nmax
  label=$1; draft=$2; type=$3; nmax=$4
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  if [ "$free" -ge 30000 ]; then export NCMOE=12; else export NCMOE=40; fi
  ./serve.sh "$draft" "$type" "$nmax" "server-$label.log" &
  spid=$!
  until grep -qE "listening on|exiting|Aborted|terminate" "server-$label.log"; do sleep 3; done
  if grep -q "listening on" "server-$label.log"; then
    echo "== $label up, ncmoe $NCMOE, VRAM used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    python3 bench.py 8611 "$label" 96 "$nmax" > "bench-$label.out" 2>&1
    grep summary "bench-$label.out"
  else
    echo "== $label FAILED to start"; tail -5 "server-$label.log"
  fi
  kill $spid; wait $spid 2>/dev/null
  echo "== $label server stopped"
}




run th-dflash2-b8  $D/unsloth/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf draft-dflash2 7
run th-mtp-3       $D/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf     draft-mtp 3
export PROMPTS=/data/nord/spec/dflash/prompts8.json
run t-mtp-7        $D/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf     draft-mtp 7
run t-incoai-b8    $D/dflash2-incoai-Q8_0.gguf                    draft-dflash2 7
echo ALL_DONE
