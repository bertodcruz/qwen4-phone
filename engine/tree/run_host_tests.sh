#!/bin/bash
# Host proof + acceptance bench for tree verification.
# For each prompt in prompts/*.ids: plain greedy (reference), chain configs, tree configs; every config after the first
# prints "identical to first config: YES/NO". usage: ./run_host_tests.sh NGEN "SWEEP" OUTDIR [prompt names...]
set -u
cd "$(dirname "$0")"
NGEN=${1:-128}; SWEEP=${2:-"0:0,0:3,8:3:1,T15:6:4:4:0:2:8,T31:8:6:4:0:2:8"}; OUT=${3:-runs}; shift 3 || true
MODEL=${MODEL:-/data/nord/nord-v0-e192.gguf}; MTP=${MTP:-/data/nord/nord-mtp2-q8d.gguf}; VOC=${VOC:-/data/nord/nord-draft-vocab.bin}
TH=${TH:-16}
mkdir -p "$OUT"
NAMES=${*:-$(ls prompts/*.ids | xargs -n1 basename | sed 's/\.ids$//')}
for n in $NAMES; do
  ${BIN:-./nord/nord-host} -m "$MODEL" --mtp "$MTP" --vocab "$VOC" -t "$TH" --ctx 2048 --batch 16 --stop 248046 \
    --prompt "prompts/$n.ids" --bench "$NGEN" --sweep "$SWEEP" > "$OUT/$n.log" 2>&1
  echo "== $n"; grep -E "^\[|identical" "$OUT/$n.log"
done
