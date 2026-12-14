#!/bin/bash
# usage: run_quant.sh NAME GATEUP_TYPE DOWN_TYPE [threads]
# Quantize ONLY routed-expert tensors from the Q8_0 source; every other tensor keeps its source type (Q8_0/BF16/F32).
B=/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973
SRC=/data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf
IM=/home/admin1/nord-llm/calib/qwen4-nord.imatrix
N=$1; GU=$2; DN=$3; T=${4:-6}
OUT=/data/nord/quant/$N.gguf
LD_LIBRARY_PATH=$B $B/llama-quantize --allow-requantize --imatrix $IM \
  --tensor-type "ffn_gate_exps=$GU" --tensor-type "ffn_up_exps=$GU" --tensor-type "ffn_down_exps=$DN" \
  --tensor-type "hc_=bf16" --tensor-type "indexer\.=bf16" --tensor-type "ssm_beta_alpha=bf16" --tensor-type "ple_conv1d=bf16" \
  $SRC $OUT Q8_0 $T > /home/admin1/nord-llm/quant/logs/quant-$N.log 2>&1
echo "exit $?" >> /home/admin1/nord-llm/quant/logs/quant-$N.log
