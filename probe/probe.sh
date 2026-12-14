#!/usr/bin/env bash
# Probe a USB-connected Android phone and write its device profile: devices/<device>.yaml
# usage: probe/probe.sh [ADB_SERIAL]      (default: the only device adb sees)
# Everything later (engine config, gate, push) reads only this file.
set -eu
cd "$(dirname "$0")/.."
S=${1:-$(adb devices | awk 'NR>1 && $2=="device"{print $1; exit}')}
[ -n "$S" ] || { echo "no phone found: plug it in and accept the USB debugging prompt"; exit 1; }
sh_() { adb -s "$S" shell "$@" </dev/null | tr -d '\r'; }
ADBROOT=$(adb -s "$S" shell id -u </dev/null | tr -d '\r')
su_() { if [ "$ADBROOT" = 0 ]; then adb -s "$S" shell "$*" </dev/null 2>/dev/null; else adb -s "$S" shell "su -c '$*'" </dev/null 2>/dev/null; fi | tr -d '\r'; }

DEV=$(sh_ getprop ro.product.device | tr 'A-Z' 'a-z'); MODEL=$(sh_ getprop ro.product.model)
SOC=$(sh_ getprop ro.soc.model); [ -n "$SOC" ] || SOC=$(sh_ getprop ro.board.platform)
ANDROID=$(sh_ getprop ro.build.version.release)
ROOT=no; [ "$(su_ id -u)" = 0 ] && ROOT=yes
RAM_KB=$(sh_ grep MemTotal /proc/meminfo | tr -dc 0-9)
HP=$(sh_ grep HugePages_Total /proc/meminfo | tr -dc 0-9); HPS=$(sh_ grep Hugepagesize /proc/meminfo | tr -dc 0-9)
FREE_GB=$(sh_ df -k /data | awk 'NR==2{printf "%.0f", $4/1048576}')
FEAT=$(sh_ grep -m1 Features /proc/cpuinfo | cut -d: -f2)
ISA=armv8-a; case "$FEAT" in *asimddp*) ISA="armv8.2-a+dotprod";; esac; case "$FEAT" in *fphp*) ISA="$ISA+fp16";; esac
WIFI=$(sh_ ip -4 addr show wlan0 | grep -o 'inet [0-9.]*' | cut -d' ' -f2 || true)
TS=$(sh_ ip -4 addr | grep -o 'inet 100\.[0-9.]*' | cut -d' ' -f2 | head -1 || true)   # Tailscale gives the phone a 100.x address

# cores: id, max kHz, CPU part (0xd0b = A76, 0xd05 = A55, 0xd03 = A53, 0xd09 = A73, 0xd41 = A78, 0x804/0x805 = Kryo 4xx Gold/Silver)
CORES=$(sh_ 'for c in /sys/devices/system/cpu/cpu[0-9]*; do n=${c##*cpu}; echo "$n $(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null || echo 0)"; done')
PARTS=$(sh_ 'grep "CPU part" /proc/cpuinfo' | awk '{print $NF}' | tr '\n' ' ')

# skin temperature sensor: a zone whose type starts with skin, else one that mentions skin (not modem/pa/camera), else xo-therm, else battery
SKIN=$(su_ 'for z in /sys/class/thermal/thermal_zone*; do echo "$z $(cat $z/type)"; done' | awk '
  { t = tolower($2) }
  t ~ /^skin/ && !a {a=$1} t ~ /skin/ && t !~ /modem|pa|camera/ && !s {s=$1} t ~ /xo-therm/ && !x {x=$1} t ~ /batt/ && !b {b=$1}
  END {print (a ? a : (s ? s : (x ? x : b)))}')

# storage read speed, MB/s: cold read of 512 MB from a large file (needs root to drop caches)
READ_MBS=""
if [ "$ROOT" = yes ]; then
  BIG=$(su_ 'find /data/local/tmp /system -xdev -type f -size +600M 2>/dev/null | head -1')
  if [ -n "$BIG" ]; then
    READ_MBS=$(su_ "sync; echo 3 > /proc/sys/vm/drop_caches; dd if=$BIG of=/dev/null bs=4M count=128 2>&1" | grep -o '[0-9.]* M/s' | cut -d' ' -f1)
  fi
fi

mkdir -p devices; F=devices/$DEV.yaml
{
  echo "# written by probe/probe.sh on $(date +%F). Edit only the 'notes' list by hand."
  echo "id: $DEV"; echo "model: $MODEL"; echo "soc: $SOC"; echo "android: $ANDROID"; echo "adb_serial: $S"; echo "wifi_ip: ${WIFI:-none}"; echo "tailscale_ip: ${TS:-none}"
  echo "root: $ROOT"
  echo "ram_kb: $RAM_KB"
  echo "hugepages: {total: ${HP:-0}, size_kb: ${HPS:-0}}"
  echo "data_free_gb: $FREE_GB"
  echo "storage_read_mbs: ${READ_MBS:-unknown}"
  echo "isa: $ISA"
  echo "cpu_parts: [$(echo $PARTS | sed 's/ /, /g')]"
  echo "cores:   # id max_khz"
  echo "$CORES" | sort -n | awk '{printf "  - [%s, %s]\n", $1, $2}'
  echo "skin_sensor: ${SKIN:-none}"
  echo "notes: []"
} > "$F"
cat "$F"
echo
[ "$ROOT" = yes ] || echo "NEXT: root the phone (AGENTS.md step 2), then run the probe again."
[ -n "$TS" ] || echo "NEXT: install Tailscale on the phone and sign in (AGENTS.md step 6) so you can reach it from anywhere."
