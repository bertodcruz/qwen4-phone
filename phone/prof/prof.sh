# prof.sh: r9 time breakdown per generated token (NORD_PROF), code then chat prompt lists, 128 tok, MTP-7 pth 0.8.
# skin logged; waits <= 38 C before each block; stops above 46 C; always restarts the lan server (r9 args in place)
cd /data/local/tmp/nord
sh /data/local/tmp/chat/chat.sh stop > /dev/null 2>&1
n=0; while [ $(grep HugePages_Free /proc/meminfo | awk '{print $2}') -lt 8 ] && [ $n -lt 20 ]; do sleep 1; n=$((n+1)); done
B="-m /data/local/tmp/q4/nord-v0-e192.gguf --vocab nord-draft-vocab.bin --cpus 7,6,0,1,2,3 --experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot 192 --mtp nord-mtp2-q8d.gguf --mtp-experts mtp2-exp-q2r.gguf --dense router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf --batch 16 --ctx 4096 --stop 248046"
st() { echo "skin $(cat /sys/class/thermal/thermal_zone93/temp) bat $(dumpsys battery | grep '  level' | tr -dc 0-9)%"; }
cool() { n=0; while [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt ${COOL:-38000} ] && [ $n -lt 450 ]; do sleep 2; n=$((n+1)); done; }
blk() {
  cool
  if [ $(cat /sys/class/thermal/thermal_zone93/temp) -gt 46000 ]; then echo "STOP: skin > 46C"; sh /data/local/tmp/chat/chat.sh start lan > /dev/null 2>&1; exit 3; fi
  echo "### $1 | $(st)"
  env $3 ./nord13 $B --prompt $2 --bench 128 --sweep 0:7:1:0:0.8 2>&1 | grep -E "^== |^\[|^PROF|rror"
  echo "    after: $(st)"
}
P=/data/local/tmp/nord/prof
blk code $P/p_code1.tok,$P/p_c1.tok,$P/p_c3.tok,$P/p_c5.tok,$P/p_c7.tok NORD_PROF=1
blk chat $P/p_c8.tok,$P/p_c9.tok,$P/p_c10.tok,$P/p_c12.tok,$P/p_t3.tok NORD_PROF=1
blk "code noprof" $P/p_code1.tok,$P/p_c1.tok X=1
sh /data/local/tmp/chat/chat.sh start lan > /dev/null 2>&1
