#!/bin/bash
# exactness unit test on the rebased build (live2), default GDN path and NORD_GDN4 path
cd "$(dirname "$0")"
for g in 0 1; do
  while [ $(( $(pgrep -fc 'nord/nord-host -m') + $(pgrep -fc 'live2/nord-host -m') )) -gt 1 ]; do sleep 15; done
  if [ $g = 1 ]; then export NORD_GDN4=1; fi
  TREETEST=1 ./live2/nord-host -m /data/nord/nord-v0-e192.gguf -t 6 --ctx 512 --batch 16 --prompt prompts/chat_piano.ids 2>&1 | grep -E "row" > runs/treetest_live_g$g.log
  echo "NORD_GDN4=$g exact rows: $(grep -c 'diff| 0 ' runs/treetest_live_g$g.log) / $(grep -c row runs/treetest_live_g$g.log)"; grep -v "diff| 0 " runs/treetest_live_g$g.log
done
