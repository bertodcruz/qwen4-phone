# hcch.sh: hc_post chunk sweep (NORD_HCCH 64/32/16), r9 MTP-7 pth 0.9, warm-up config + measured config per process,
# alternated twice; cool <= 38 C, skin stop 46 C; restarts the lan server at the end. Token md5 per run (exactness).
cd /data/local/tmp/nord
sh /data/local/tmp/chat/chat.sh stop > /dev/null 2>&1
n=0; while [ $(grep HugePages_Free /proc/meminfo | awk '{print $2}') -lt 8 ] && [ $n -lt 20 ]; do sleep 1; n=$((n+1)); done
B="-m /data/local/tmp/q4/nord-v0-e192.gguf --vocab nord-draft-vocab.bin --cpus 7,6,0,1,2,3 --experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot 192 --mtp nord-mtp2-q8d.gguf --mtp-experts mtp2-exp-q2r.gguf --dense router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf --batch 16 --ctx 4096 --stop 248046"
st() { echo "skin $(cat /sys/class/thermal/thermal_zone93/temp) bat $(dumpsys battery | grep '  level' | tr -dc 0-9)%"; }
cool() { n=0; while [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 38000 ] && [ $n -lt 450 ]; do sleep 2; n=$((n+1)); done; }
P=/data/local/tmp/nord/prof
for r in 1 2; do for p in code1 c8 c1 t3; do for ch in on off; do
  cool
  if [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 46000 ]; then echo "STOP: skin > 46C"; break 3; fi
  echo "### r$r $p vsig=$ch | $(st)"
  env NORD_PROF=1 $( [ $ch = off ] && echo NORD_VSIG_OFF=1 || echo X=1) SHOWTOK=1 ./nord20 $B --prompt $P/p_$p.tok --bench 128 --sweep 0:7:1:0:0.9,0:7:1:0:0.9 > $P/hc_out.txt 2>&1
  grep -E "^\[" $P/hc_out.txt | tail -1 | sed -E 's/\| drafted.*//'
  grep -E "^PROFHC" $P/hc_out.txt | tail -1
  echo "  md5 $(grep tokens: $P/hc_out.txt | tail -1 | md5sum | cut -c1-8)"
done; done; done
sh /data/local/tmp/chat/chat.sh start lan > /dev/null 2>&1
