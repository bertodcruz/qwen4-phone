#!/bin/bash
# block until the shared GPU has at least $1 MiB free (polls every 30 s)
NEED=${1:-31000}
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$FREE" -ge "$NEED" ] && break
  sleep 30
done
