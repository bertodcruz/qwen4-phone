#!/system/bin/sh
# gate.sh <max wait s> <cmd...>: wait until no engine benchmark runs (the idle --serve engine is fine), then run cmd
# with a 28 s timeout. Prints BUSY and exits 3 if the phone never got quiet.
W=$1; shift; n=0
busy() { ps -A -o ARGS | grep -E "ab[0-9]*\.sh|nord[0-9]* -m|bench\.sh|llama-" | grep -v -E "grep|--serve" | grep -q . ; }
while busy; do n=$((n+1)); [ $n -ge $W ] && { echo BUSY; exit 3; }; sleep 1; done
echo "quiet after ${n}s, load $(cut -d' ' -f1-3 /proc/loadavg), hugepages free $(grep HugePages_Free /proc/meminfo | awk '{print $2}')"
cd /data/local/tmp/q4/gpuoff && timeout 28 "$@"
