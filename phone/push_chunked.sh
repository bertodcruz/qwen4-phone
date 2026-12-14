#!/usr/bin/env bash
# Push a big file to the phone in 1 GB chunks over USB (fast), falling back to Wi-Fi
# per chunk if USB drops. Reassembles and verifies sha256 on the phone.
# usage: push_chunked.sh LOCAL_FILE REMOTE_DIR
set -u
SRC=$1; DST=$2; NAME=$(basename "$SRC")
# the phone push.sh names (ADB_SERIAL), and over Wi-Fi only that same phone (WIFI_SERIAL): never another phone adb sees
USB=${ADB_SERIAL:-${SERIAL:-}}; WIFI=${WIFI_SERIAL:-}
CH=/data/nord/chunks/$NAME; mkdir -p "$CH"
[ -f "$CH/.split-done" ] || { rm -f "$CH"/part_*; split -b 1G -d -a 2 "$SRC" "$CH/part_"; sha256sum "$SRC" | cut -d' ' -f1 > "$CH/sha256"; touch "$CH/.split-done"; }
any() { for s in $USB $WIFI; do adb -s $s get-state >/dev/null 2>&1 && { echo $s; return; }; done; }
adb -s $(any) shell mkdir -p "$DST/.parts-$NAME"
for p in "$CH"/part_*; do
  b=$(basename "$p"); sz=$(stat -c%s "$p")
  for try in 1 2 3 4 5 6; do
    s=$USB; adb -s $USB get-state >/dev/null 2>&1 || s=$WIFI
    have=$(adb -s $s shell stat -c%s "$DST/.parts-$NAME/$b" 2>/dev/null | tr -d '\r')
    [ "$have" = "$sz" ] && break
    echo "$(date +%T) $b via $([ $s = $USB ] && echo usb || echo wifi) try $try"
    adb -s $s push "$p" "$DST/.parts-$NAME/$b" >/dev/null 2>&1
  done
done
s=$(any)
adb -s $s shell "cat $DST/.parts-$NAME/part_* > $DST/$NAME && rm -rf $DST/.parts-$NAME && sha256sum $DST/$NAME" | tee /dev/stderr | grep -q "$(cat $CH/sha256)" && echo "OK $NAME verified" || echo "CHECKSUM MISMATCH $NAME"
