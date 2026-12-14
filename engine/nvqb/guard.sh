#!/system/bin/sh
# run "$@" only if no engine benchmark is running on the phone (checked twice, 5 s apart); prints BUSY otherwise
cd /data/local/tmp/nvqb
busy() { ps -A -o ARGS | grep -E "\.sh |nord2 |nord -m|nord-cortex|/bench|^bench|llama" | grep -v -E "grep|guard.sh|nordchat" ; }
b=$(busy); [ -n "$b" ] && { echo "BUSY: $b" | head -3; exit 3; }
sleep 5
b=$(busy); [ -n "$b" ] && { echo "BUSY: $b" | head -3; exit 3; }
echo RUN; "$@"
