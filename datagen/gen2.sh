#!/bin/bash
# guesser data: thinking-off completions from Qwen4 Q8 (phone mode), resumable
cd /data/nord/drafter-data
rm -f /data/nord/mtp-tune/STOP_NOTHINK STOP_GEN
source /home/admin1/nord-llm/quant/gpu_wait.sh
gpu_wait 42 "datagen server"
nohup bash serve.sh > /data/nord/mtp-tune/logs/server-gen2.log 2>&1 &
echo $! > /data/nord/mtp-tune/server-gen2.pid
until curl -s -m 2 http://127.0.0.1:8091/health | grep -q ok; do sleep 10; done
echo "server up $(date +%T)"
cd /data/nord/mtp-tune
/home/admin1/ogad-action/venv/bin/python scripts/gen_nothink.py --workers 16 --train-target 6000 >> logs/gen_nothink2.log 2>&1
echo "gen done $(date +%T)"
