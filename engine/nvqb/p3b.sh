#!/system/bin/sh
cd /data/local/tmp/nvqb
echo "== cold 8 cores MoE routing (N tokens x top-8 of 256)"; SEC=0.8 FMTS=nvqb,nvq,q2r ./nvqb_bench moe 1 2 4 8 16 | grep N=
