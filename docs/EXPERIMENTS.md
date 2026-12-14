# Experiments log

Short results of each idea tried after the first release, with the numbers that decided it. Every number is from
held-out text (`calib/heldout/ho60.txt`, vs Q8_0 at 8 experts) or the benchmarks in [BENCHMARKS.md](BENCHMARKS.md).

## Repetition-loop counter (14 Dec)

`bench/loops.py` counts an answer as a loop when it hit the length cap and its last 60 characters appear 3 or more
times in its last 1,500 characters. It reproduces the published counts: Q8_0 8 experts 0, phone 8 experts 7,
Q8_0 4 experts 13, phone 4 experts 87 (of 1,462 answers).

## Per-token expert count (14 Dec): no gain

Rule: use the smallest k in 4..8 whose share of the top-8 router weight reaches p. Calibration val split, vs Q8 k8:

| setting | avg experts | KL | same top token |
|---|---|---|---|
| k4 | 4.00 | 0.266 | 85.9% |
| p0.6 | 4.47 | 0.241 | 86.6% |
| k5 | 5.00 | 0.205 | 87.6% |
| p0.7 | 5.28 | 0.196 | 87.7% |
| k6 | 6.00 | 0.174 | 88.7% |
| p0.8 | 6.23 | 0.172 | 89.0% |
| k8 | 8.00 | 0.156 | 89.3% |

Quality follows the average expert count: a fixed k at the same average gives the same KL. Dropped.

## Hadamard rotation before NVQ2 (14 Dec): worse

Block Hadamard on each expert matrix's input dimension, then the production NVQ2 encoder. MoE block output error on 16k
held-out tokens, real routing (lower is better):

| layer | none | block 64 | block 128 | full |
|---|---|---|---|---|
| 5 | 0.1317 | 0.1352 | 0.1356 | 0.1355 |
| 20 | 0.1475 | 0.1551 | 0.1552 | 0.1561 |
| 35 | 0.1680 | 0.1765 | 0.1771 | 0.1771 |

Rotation adds 3-5% error. NVQ2's learned 2-D codebooks with per-64 scales and activation-weighted fitting already
handle outliers; rotation smears the per-channel weighting. Dropped. `quant/s3/hstudy.py`.
