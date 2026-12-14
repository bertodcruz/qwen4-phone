# Experiments log

Short results of each idea tried after the first release, with the numbers that decided it. Every number is from
held-out text (`calib/heldout/ho60.txt`, vs Q8_0 at 8 experts) or the benchmarks in [BENCHMARKS.md](BENCHMARKS.md).

## Repetition-loop counter (14 Dec)

`bench/loops.py` counts an answer as a loop when it hit the length cap and its last 60 characters appear 3 or more
times in its last 1,500 characters. It reproduces the published counts: Q8_0 8 experts 0, phone 8 experts 7,
Q8_0 4 experts 13, phone 4 experts 87 (of 1,462 answers).
