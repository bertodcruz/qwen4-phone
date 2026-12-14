#!/bin/bash
# v2 drafting bench on the rebased build (live2): at most 2 nord-host runs of this tree at once
cd "$(dirname "$0")"
SW="0:0,0:3,T7:4:3:3:0:2:8,T15:6:4:4:0:2:8,T31:8:6:4:0:2:8"
for n in "$@"; do
  while [ $(( $(pgrep -fc 'nord/nord-host -m') + $(pgrep -fc 'live2/nord-host -m') )) -gt 1 ]; do sleep 20; done
  BIN=./live2/nord-host TH=6 ./run_host_tests.sh 64 "$SW" runs/v2 "$n" > "runs/v2_$n.txt" 2>&1 &
  sleep 90
done
wait
