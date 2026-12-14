#!/usr/bin/env bash
# Check a phone against the release: the eight gate prompts through its chat server, answers compared word for word
# with gate/golden (decoding is greedy and exact, so any difference means something is broken), then speed.
# usage: gate/check.sh devices/<id>.yaml
set -u
cd "$(dirname "$0")/.."
P=$1; D=$(awk '/^adb_serial:/{print $2}' $P); IP=$(awk '/^wifi_ip:/{print $2}' $P); SK=$(awk '/^skin_sensor:/{print $2}' $P)
U=http://$IP:8080; O=gate/out-check; mkdir -p $O; bad=0
curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @gate/rl/hi.json > /dev/null   # load the model
for p in code1 g1 g3 g5 g7 g13 t1 t3; do
  k=$(adb -s $D shell cat $SK/temp </dev/null | tr -dc 0-9)
  [ "${k:-0}" -gt 46000 ] && { echo "STOP: phone at $((k/1000)) C, let it cool and run again"; exit 3; }
  curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @gate/rl/$p.json > $O/$p.json
  python3 - $O/$p.json gate/golden/$p.txt $p <<'PY' || bad=1
import json, sys
r = json.load(open(sys.argv[1])); t = r['timings']; got = r['choices'][0]['message']['content']
same = got == open(sys.argv[2]).read()
print(f"{sys.argv[3]:6s} {t['predicted_per_second']:5.2f} tok/s  {'same as release' if same else 'DIFFERENT from release'}")
sys.exit(0 if same else 1)
PY
done
[ $bad = 0 ] && echo "PASS: answers match the release" || echo "FAIL: answers differ, see gate/out-check vs gate/golden"
