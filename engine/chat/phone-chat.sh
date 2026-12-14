#!/bin/bash
# Host side: ./phone-chat.sh push | start | stop | ui | open | status | shot [name]
#   push   build nordchat (static aarch64) and copy the chat files to /data/local/tmp/chat
#   start  start the server on the phone (127.0.0.1:8080); stop stops it and any engine it started
#   server headless Wi-Fi server: apps force-stopped, screen off, no Doze, listens on 0.0.0.0:8080 and :1234
#   ui     start the Android UI if it is stopped, then open the page in the browser; open = just open the page
set -e; A="adb ${SERIAL:+-s $SERIAL}"; H=$(cd "$(dirname "$0")" && pwd); D=/data/local/tmp/chat
case "$1" in
push)
  NDK=~/Android/Sdk/ndk/30.0.16248370
  $NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang -O2 -static -o $H/nordchat $H/nordchat.c
  gzip -9 -c $H/vocab.json > $H/vocab.json.gz
  $A shell "mkdir -p $D"; for f in nordchat index.html tok.js vocab.json.gz vocab.txt merges.txt engine.sh chat.sh; do $A push $H/$f $D/ >/dev/null; done
  $A shell "chmod 755 $D/nordchat; chmod 777 $D"; echo pushed ;;
start|stop|status|ui|open|server) $A shell "sh $D/chat.sh $1 $2" ;;
shot) $A exec-out screencap -p > $H/${2:-shot}.png; echo $H/${2:-shot}.png ;;
*) echo "usage: $0 push|start [lan]|stop|status|server|ui|open|shot [name]" ;;
esac
