#!/bin/bash
# draft-config gate through the live server: 6 code prompts + t1 + t3, 256 tok, configs alternated twice, cool <35 C
# before each config, skin stop 46 C. Writes draft.cfg per config (read by the server per request); restores ORIG at the end.
# usage: cfg_gate.sh CFG1 CFG2 ...   (e.g. 0:3:1:0:0 0:7:1:0:0.8 0:7:1:0:0.9)
S=${GATE_DIR:-$HOME/nord-gate}; D=${PHONE_ADB:?set PHONE_ADB to the phone's adb ip:port}; U=${PHONE_URL:-http://${D%:*}:8080}; O=$S/cgate; mkdir -p $O
PR="code1 g1 g3 g5 g7 g13 t1 t3"; F=/data/local/tmp/chat/draft.cfg
ORIG=$(adb -s $D shell cat $F | tr -d '\r\n')
st() { adb -s $D shell 'echo "bat $(dumpsys battery | grep "  level" | tr -dc 0-9)% skin $(cat /sys/class/thermal/thermal_zone93/temp)"' | tr -d '\r'; }
sk() { adb -s $D shell cat /sys/class/thermal/thermal_zone93/temp | tr -dc 0-9; }
cool() { for i in $(seq 1 90); do [ "$(sk)" -lt 35000 ] && return; sleep 20; done; }
setc() { adb -s $D shell "echo $1 > $F"; }
fin() { setc "$ORIG"; echo "restored draft.cfg $ORIG"; }
for r in 1 2; do
  for c in "$@"; do
    cool; setc $c; curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @$S/rl/hi.json > /dev/null
    echo "### $c r$r | $(st)"
    for p in $PR; do
      if [ "$(sk)" -gt 46000 ]; then echo "STOP: skin > 46C"; fin; exit 3; fi
      curl -s -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' -d @$S/rl/$p.json > "$O/$c-r$r-$p.json"
      python3 -c "import json; t=json.load(open('$O/$c-r$r-$p.json'))['timings']; print('  $p %.2f tok/s %.2f tok/pass drafted %d' % (t['predicted_per_second'], t['tokens_per_pass'], t['draft_n']))"
    done
  done
done
echo "### $(st)"
python3 - $O "$PR" "$@" <<'PY'
import json, sys
O, PR, C = sys.argv[1], sys.argv[2].split(), sys.argv[3:]
code = [p for p in PR if p not in ('t1', 't3')]
for c in C:
    ms = []
    for r in (1, 2):
        t = {p: json.load(open(f'{O}/{c}-r{r}-{p}.json'))['timings'] for p in PR}
        m = lambda ps, k: sum(t[p][k] for p in ps) / len(ps)
        ms.append(m(code, 'predicted_per_second'))
        print(f"{c} r{r}: code mean {m(code,'predicted_per_second'):.2f} tok/s ({m(code,'tokens_per_pass'):.2f} tok/pass) | t1 {t['t1']['predicted_per_second']:.2f} | t3 {t['t3']['predicted_per_second']:.2f}")
    print(f"{c}: code mean over 2 runs {sum(ms)/2:.2f}")
PY
fin
