#!/bin/bash
# start remaining prompts with at most 2 nord-host runs of this tree at once (a new one only when <= 1 is running)
cd "$(dirname "$0")"
SW="0:0,0:3,8:3:1,T7:4:3:3:0:2:8,T15:6:4:4:0:2:8,T31:8:6:4:0:2:8"
for n in "$@"; do
  while [ "$(pgrep -fc 'nord/nord-host -m')" -gt 1 ]; do sleep 20; done
  TH=6 ./run_host_tests.sh 64 "$SW" runs/bench "$n" > "runs/q_$n.txt" 2>&1 &
  sleep 60
done
wait
