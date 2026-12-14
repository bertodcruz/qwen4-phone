#!/system/bin/sh
# one guarded phone session (< 30 s): correctness, cache-hot single A76 / single A55 kernel cost, cold 8-core MoE layer pass
cd /data/local/tmp/nvqb
./nvqb_check ref_w0.bin | grep WORST; ./nvqb_check ref_w2.bin | grep WORST
echo "== hot A76 (cpu7)"; SLOTS=1 CPUS=7 SEC=0.25 ./nvqb_bench uni 1 2 4 8
LANEV=1 SLOTS=1 CPUS=7 SEC=0.25 FMTS=nvqb ./nvqb_bench uni 4 8 | sed 's/nvq2-batch/nvqb-lane1/'
SMALL=1 SLOTS=1 CPUS=7 SEC=0.25 FMTS=nvqb ./nvqb_bench uni 1 2 | sed 's/nvq2-batch/nvqb-rowq /'
echo "== hot A55 (cpu0)"; SLOTS=1 CPUS=0 SEC=0.25 ./nvqb_bench uni 1 2 4 8
LANEV=1 SLOTS=1 CPUS=0 SEC=0.25 FMTS=nvqb ./nvqb_bench uni 4 8 | sed 's/nvq2-batch/nvqb-lane1/'
SMALL=1 SLOTS=1 CPUS=0 SEC=0.25 FMTS=nvqb ./nvqb_bench uni 1 2 | sed 's/nvq2-batch/nvqb-rowq /'
echo "== cold 8 cores"; SEC=0.25 ./nvqb_bench uni 1 2 4 8 16
