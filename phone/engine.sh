#!/system/bin/sh
# Runs the nord engine for nordchat (on the phone). Settings come from engine.args, written by phone/mkargs.py.
#   engine.sh PROMPTFILE MAX   one-shot: load, prefill, decode, print tokens, exit
#   engine.sh --serve          resident mode
cd /data/local/tmp/nord || exit 1
. /data/local/tmp/chat/engine.args            # sets MODEL, ARGS, SWEEP and links ./nord to this pack's engine
if pidof nord >/dev/null; then echo "E engine busy: another nord run is active. Try again when it finishes."; exit 3; fi
if [ "$1" = "--serve" ]; then exec ./nord -m $MODEL $ARGS --sweep $SWEEP --serve; fi
exec ./nord -m $MODEL $ARGS --prompt "$1" --bench "$2" --sweep $SWEEP
