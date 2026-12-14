#!/system/bin/sh
# run on phone: sh phone_bench.sh NGEN [extra args]
sh /data/local/tmp/q4/tune.sh >/dev/null
cd /data/local/tmp/nord
grep -E "HugePages_Free|MemAvailable" /proc/meminfo
./nord -m /data/local/tmp/q4/nord-v0-e192.gguf --cpus 7,6,0,1,2,3,4,5 --bench ${1:-32} $2 $3 $4 $5
echo NORD_DONE
