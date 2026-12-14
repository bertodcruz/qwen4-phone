#!/bin/bash
# usage: source gpu_wait.sh; gpu_wait NEED_GB [LABEL]
# Shared-GPU rule: launch only if >= 20 GB stays free after this job takes NEED_GB. Otherwise wait (check every 30 s).
gpu_wait() {
  local need=$1 label=${2:-job} free
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1)
    if [ "$free" -ge $(( (need + 20) * 1024 )) ]; then
      echo "[gpu_wait] $(date +%T) $label: ${free} MiB free, needs ${need} GB + 20 GB reserve -> launch" >&2
      return 0
    fi
    echo "[gpu_wait] $(date +%T) $label: ${free} MiB free < $(( need + 20 )) GB -> waiting" >&2
    sleep 30
  done
}
