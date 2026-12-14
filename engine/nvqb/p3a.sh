#!/system/bin/sh
cd /data/local/tmp/nvqb
./nvqb_check ref_w0.bin | grep WORST; ./nvqb_check ref_w2.bin | grep WORST
echo "== cold 8 cores uni (PF=1)"; SEC=0.6 FMTS=nvqb,nvqb-np,q2r ./nvqb_bench uni 1 2 4 8 16 | grep N=
echo "== PF=2"; PF=2 SEC=0.6 FMTS=nvqb,q2r ./nvqb_bench uni 4 8 | grep N=
