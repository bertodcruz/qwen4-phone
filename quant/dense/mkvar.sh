#!/bin/bash
# usage: mkvar.sh NAME [--dry-run] -- [extra --tensor-type overrides...]
# Requantize ONE tensor group of the dense-Q8 + IQ3-experts base (/data/nord/nord-v1d8-full.gguf).
# Same-type tensors are byte-copied by llama-quantize, so only the overridden group changes.
B=/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973
BASE=${BASE:-/data/nord/nord-v1d8-full.gguf}
IM=${IM:-/home/admin1/nord-llm/calib/qwen4-nord.imatrix}
N=$1; shift
DRY=""; if [ "$1" == "--dry-run" ]; then DRY="--dry-run"; shift; fi
OUT=/data/nord/dense/$N.gguf
LD_LIBRARY_PATH=$B $B/llama-quantize $DRY --allow-requantize --imatrix $IM \
  --tensor-type "ffn_gate_exps=iq3_xxs" --tensor-type "ffn_up_exps=iq3_xxs" --tensor-type "ffn_down_exps=iq3_s" \
  --tensor-type "per_layer_token_embd=iq4_nl" --tensor-type "ple_conv1d=bf16" \
  "$@" $BASE $OUT Q8_0 12 > /home/admin1/nord-llm/quant/dense/logs/quant-$N.log 2>&1
echo "exit $?" >> /home/admin1/nord-llm/quant/dense/logs/quant-$N.log
