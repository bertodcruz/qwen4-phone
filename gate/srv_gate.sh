#!/bin/bash
# phone ship gate: configs A and B (engine.args.<cfg>), 6 code prompts + t1 + t3 through the server, 256 tok, alternated twice; means
# usage: gate/srv_gate.sh devices/<id>.yaml A B   (configs are gate/engine.args.<name>)   (leaves A live at the end; skin checked before every request, stops above 46 C)
S=$(cd "$(dirname "$0")" && pwd); P=$1; shift
D=$(awk '/^adb_serial:/{print $2}' $P); IP=$(awk '/^wifi_ip:/{print $2}' $P); SK=$(awk '/^skin_sensor:/{print $2}' $P)
U=http://$IP:8080; O=$S/out; mkdir -p $O
A=$1; B=$2; PR="code1 g1 g3 g5 g7 g13 t1 t3"
st() { adb -s $D shell "echo bat \$(dumpsys battery | grep '  level' | tr -dc 0-9)% skin \$(cat $SK/temp)" | tr -d '\r'; }
cool() { for i in $(seq 1 90); do k=$(adb -s $D shell cat $SK/temp | tr -dc 0-9); [ "${k:-99999}" -lt 38000 ] && return; sleep 20; done; }
sw() {
  adb -s $D push $S/engine.args.$1 /data/local/tmp/chat/engine.args > /dev/null
  adb -s $D shell 'sh /data/local/tmp/chat/chat.sh stop; sh /data/local/tmp/chat/chat.sh start lan' > /dev/null
  sleep 5; curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @$S/rl/hi.json > /dev/null
}
for r in 1 2; do
  for c in $A $B; do
    cool; sw $c; echo "### $c r$r | $(st)"
    for p in $PR; do
      sk=$(adb -s $D shell cat $SK/temp | tr -dc 0-9)
      if [ "${sk:-0}" -gt 42000 ]; then echo "  pause: skin $sk > 42C"; for i in $(seq 1 60); do sk=$(adb -s $D shell cat $SK/temp | tr -dc 0-9); [ "${sk:-99999}" -lt 39000 ] && break; sleep 20; done; fi
      if [ "${sk:-0}" -gt 46000 ]; then echo "STOP: skin $sk > 46C"; sw $A; echo "left $A live"; exit 3; fi
      curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @$S/rl/$p.json > $O/$c-r$r-$p.json
      python3 -c "import json; t=json.load(open('$O/$c-r$r-$p.json'))['timings']; print('  $p %.2f tok/s %.2f tok/pass' % (t['predicted_per_second'], t['tokens_per_pass']))"
    done
  done
done
echo "### $(st)"
python3 - $O "$A" "$B" "$PR" <<'PY'
import json, sys
O, A, B, PR = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split()
code = [p for p in PR if p not in ('t1', 't3')]
for c in (A, B):
    for r in (1, 2):
        t = {p: json.load(open(f'{O}/{c}-r{r}-{p}.json'))['timings'] for p in PR}
        m = lambda ps, k: sum(t[p][k] for p in ps) / len(ps)
        print(f"{c} r{r}: code mean {m(code,'predicted_per_second'):.2f} tok/s ({m(code,'tokens_per_pass'):.2f} tok/pass) | t1 {t['t1']['predicted_per_second']:.2f} | t3 {t['t3']['predicted_per_second']:.2f}")
PY
sw $A; echo "left $A live"
