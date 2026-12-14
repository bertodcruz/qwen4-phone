#!/bin/bash
# usage: run_kld_ho2.sh MODEL.gguf NAME [threads] [extra llama args]
# KLD vs Q8_0 base logits on ~/nord-llm/calib/heldout2/ho2.txt (python stdlib + man pages + READMEs; unrelated to every calib set), n_ctx 512 (same as /data/nord/quant/ho2-q8-logits.bin)
B=/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973
R=/data/home/ogad-action/llama-bin/rt/cudart-llama-b12415-bin-ubuntu-cuda-12.8-x64   # CUDA 12 runtime for libggml-cuda
NGL=${NGL:-99}   # GPU offload by default; NGL=0 for CPU
M=$1; N=$2; T=${3:-16}; shift 3
T=$(( T > 16 ? 16 : T ))   # cap: share the host with the engine agent
[ "$NGL" != 0 ] && { source /home/admin1/nord-llm/quant/gpu_wait.sh; gpu_wait 37 "kld $N"; }   # >= 20 GB must stay free
LD_LIBRARY_PATH=$B:$R $B/llama-perplexity -m $M -f /home/admin1/nord-llm/calib/heldout2/ho2.txt -c 512 -b 2048 -t $T -ngl $NGL \
  --kl-divergence-base /data/nord/quant/ho2-q8-logits.bin --kl-divergence "$@" > /home/admin1/nord-llm/quant/logs/kldho2-$N.log 2>&1
echo "exit $?" >> /home/admin1/nord-llm/quant/logs/kldho2-$N.log
grep -E "Mean PPL\(Q\)|Mean    KLD|Same top p|99.0%   KLD" /home/admin1/nord-llm/quant/logs/kldho2-$N.log
