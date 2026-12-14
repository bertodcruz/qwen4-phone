#!/system/bin/sh
# cold 8-core MoE layer pass, interleaved rounds
cd /data/local/tmp/nvqb
echo "== cold 8 cores uni"; SEC=0.6 FMTS=nvqb,nvq,q2r ./nvqb_bench uni 1 2 4 8 16 | grep N=
