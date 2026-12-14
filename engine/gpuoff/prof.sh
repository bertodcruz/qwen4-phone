#!/system/bin/sh
cd /data/local/tmp/q4/gpuoff; GPUOFF_PROF=1 GPUOFF_REPACK=1 ONLY_NT=4 ONLY_SK=0 ./bench gpu qkv8 8 20 & sleep 3; cat /sys/class/kgsl/kgsl-3d0/gpuclk /sys/class/kgsl/kgsl-3d0/gpu_busy_percentage; wait
