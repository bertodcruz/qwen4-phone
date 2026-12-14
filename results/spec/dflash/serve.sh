#!/bin/bash
# serve.sh DRAFT_GGUF SPEC_TYPE NMAX LOG -> low-VRAM Q8 target (all experts on CPU) + drafter on port 8611
B="/home/admin1/.config/Off Grid AI Desktop/engines/linux-llama-cuda-b13145/llama-cuda"
export LD_LIBRARY_PATH="$B:/home/admin1/ogad-action/llama-bin/llama-b12415"
exec "$B/llama-server" -m /data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf -ngl 99 --n-cpu-moe ${NCMOE:-40} \
  -c 4096 -np 1 -fa on --no-mmproj --host 127.0.0.1 --port 8611 -md "$1" --spec-type "$2" \
  --spec-draft-n-max "$3" -ngld all --no-warmup > "$4" 2>&1
