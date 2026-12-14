#!/system/bin/sh
# Qwen4-only tuning for OnePlus Nord (SM7250). Run as root. Idempotent.
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  echo performance > $p/scaling_governor
  cat $p/scaling_max_freq > $p/scaling_min_freq
done
for d in /sys/class/devfreq/*cpu*-ddr-bw /sys/class/devfreq/*cpu-cpu-llcc-bw /sys/class/devfreq/*llcc*; do
  [ -w $d/governor ] && echo performance > $d/governor 2>/dev/null
done
swapoff /dev/block/zram0 2>/dev/null
echo 1 > /proc/sys/vm/swappiness 2>/dev/null
echo 0 > /proc/sys/kernel/sched_schedstats 2>/dev/null
for q in /sys/block/sd*/queue; do echo 32 > $q/read_ahead_kb; echo none > $q/scheduler 2>/dev/null; done
# keep all 6 little cores online (core_ctl isolates 2 when idle; nord pins threads to them)
echo 6 > /sys/devices/system/cpu/cpu0/core_ctl/min_cpus 2>/dev/null
echo "tuned: $(cat /sys/devices/system/cpu/cpufreq/policy7/scaling_cur_freq) $(cat /sys/class/devfreq/soc:qcom,cpu-llcc-ddr-bw/governor)"
