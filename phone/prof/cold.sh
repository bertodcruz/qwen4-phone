# cold.sh: page-fault cost and NORD_COLDLAST A/B on r9 (MTP-7 pth 0.9), 128 tok. Each measured run starts with the experts file
# dropped from the page cache (fadv); modes alternate per round; a final warm run (no drop) bounds the zero-fault speed.
# cool <= 38 C before each run, skin stop 46 C (also mid-run), always restarts the lan server.
cd /data/local/tmp/nord
sh /data/local/tmp/chat/chat.sh stop > /dev/null 2>&1
n=0; while [ $(grep HugePages_Free /proc/meminfo | awk '{print $2}') -lt 8 ] && [ $n -lt 20 ]; do sleep 1; n=$((n+1)); done
B="-m /data/local/tmp/q4/nord-v0-e192.gguf --vocab nord-draft-vocab.bin --cpus 7,6,0,1,2,3 --experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot 192 --mtp nord-mtp2-q8d.gguf --mtp-experts mtp2-exp-q2r.gguf --dense router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf --batch 16 --ctx 4096 --stop 248046"
st() { echo "skin $(cat /sys/class/thermal/thermal_zone93/temp) bat $(dumpsys battery | grep '  level' | tr -dc 0-9)%"; }
cool() { n=0; while [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 38000 ] && [ $n -lt 450 ]; do sleep 2; n=$((n+1)); done; }
P=/data/local/tmp/nord/prof
run() {   # run LABEL PROMPT COLDLAST DROP
  cool
  if [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 46000 ]; then echo "STOP: skin > 46C"; sh /data/local/tmp/chat/chat.sh start lan > /dev/null 2>&1; exit 3; fi
  d=""; [ "$4" = 1 ] && d=$(./fadv qwen4-experts-nvq2-v3hi.nvq)
  echo "### $1 $2 coldlast=$3 drop=$4 | $d | $(st)"
  NORD_COLDLAST=$3 ./nord15 $B --prompt $P/p_$2.tok --bench 128 --sweep 0:7:1:0:0.9 > $P/cold_out.txt 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do if [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 46000 ]; then kill $pid; echo "STOP mid-run"; fi; sleep 2; done
  echo "  tokens md5 $(grep tokens: $P/cold_out.txt | md5sum | cut -c1-8)"
  grep -E "^\[" $P/cold_out.txt | sed -E 's/ \| mtp:.*majflt/ | majflt/; s/ avail.*cold experts/ | cold experts/; s/ \| Nhist.*//'
}
for p in code1 c1 c8 t3; do
  run r1 $p 0 1; run r1 $p 1 1
  run r2 $p 1 1; run r2 $p 0 1
  run warm $p 1 0
done
sh /data/local/tmp/chat/chat.sh start lan > /dev/null 2>&1
