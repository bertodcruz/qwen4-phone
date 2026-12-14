#!/system/bin/sh
# on the phone: time nordvis with different cores / token caps (engine must be idle)
D=/data/local/tmp/chat; P=$D/img/bench.jpg; cd $D
for cfg in "256 4 0-3" "256 6 7,6,0,1,2,3" "256 2 6-7" "144 6 7,6,0,1,2,3"; do
  set -- $cfg
  s=$(date +%s.%N); out=$(./nordvis vocab-qwen4.gguf mmproj-qwen4.gguf $P $D/img/bench.emb $1 $2 $3 2>/dev/null | grep -E "^OK|^ERR"); e=$(date +%s.%N)
  echo "cap=$1 threads=$2 cpus=$3 -> $out  $(echo "$e - $s" | bc 2>/dev/null || awk "BEGIN{print $e-$s}")s"
done
rm -f $D/img/bench.emb
