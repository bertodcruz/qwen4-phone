# pth.sh: r9 pth sweep per prompt: warm-up 0.8 (discard), 0.8, 0.9, 0.95, 0.7, 0.8 (drift check)
# skin also checked mid-run by a watcher that kills only our nord13. Always restarts the lan server (r9 args in place).
cd /data/local/tmp/nord
sh /data/local/tmp/chat/chat.sh stop > /dev/null 2>&1
n=0; while [ $(grep HugePages_Free /proc/meminfo | awk '{print $2}') -lt 8 ] && [ $n -lt 20 ]; do sleep 1; n=$((n+1)); done
B="-m /data/local/tmp/q4/nord-v0-e192.gguf --vocab nord-draft-vocab.bin --cpus 7,6,0,1,2,3 --experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot 192 --mtp nord-mtp2-q8d.gguf --mtp-experts mtp2-exp-q2r.gguf --dense router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf --batch 16 --ctx 4096 --stop 248046"
st() { echo "skin $(cat /sys/class/thermal/thermal_zone93/temp) bat $(dumpsys battery | grep '  level' | tr -dc 0-9)%"; }
cool() { n=0; while [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 38000 ] && [ $n -lt 450 ]; do sleep 2; n=$((n+1)); done; }
P=/data/local/tmp/nord/prof
for p in code1 c1 c3 c5 c7 c8 c9 c10 c12 t3; do
  cool
  if [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 46000 ]; then echo "STOP: skin > 46C"; break; fi
  echo "### $p | $(st)"
  ./nord13 $B --prompt $P/p_$p.tok --bench 128 --sweep 0:7:1:0:0.8,0:7:1:0:0.8,0:7:1:0:0.9,0:7:1:0:0.95,0:7:1:0:0.7,0:7:1:0:0.8 > $P/out_$p.txt 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    if [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 46000 ]; then kill $pid; echo "STOP: skin > 46C mid-run"; fi
    sleep 2
  done
  grep -E "^\[" $P/out_$p.txt | cut -c1-120
  echo "    after: $(st)"
done
sh /data/local/tmp/chat/chat.sh start lan > /dev/null 2>&1
