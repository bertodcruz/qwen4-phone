#!/bin/sh
# q.sh "cmd1" "cmd2" ... : run each bench command on the phone through gate.sh (waits for a quiet phone, 28 s cap each)
for c in "$@"; do echo "### $c"; adb ${SERIAL:+-s $SERIAL} shell "sh /data/local/tmp/q4/gpuoff/gate.sh 1200 $c" 2>&1; done
