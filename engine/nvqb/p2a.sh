#!/system/bin/sh
# hot single-core kernel cost (A76 cpu7, A55 cpu0), interleaved rounds
cd /data/local/tmp/nvqb
./nvqb_check ref_w0.bin | grep WORST; ./nvqb_check ref_w2.bin | grep WORST
echo "== hot A76 (cpu7)"; SLOTS=1 CPUS=7 SEC=0.5 FMTS=nvqb,nvqb-l2,nvq,q2r ./nvqb_bench uni 4 8 | grep N=
echo "== hot A55 (cpu0)"; SLOTS=1 CPUS=0 SEC=0.6 FMTS=nvqb,nvqb-l2,nvq,q2r ./nvqb_bench uni 4 8 | grep N=
