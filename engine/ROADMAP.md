# nord engine roadmap

## Target (13 Dec 2026)

20 tok/s on code on the OnePlus Nord, with held-out same-top-token >= 80% (bar lowered from 88% by Ali on 13 Dec
to trade quality for speed). Every change still wins a two-round phone race before it goes live.
Live: r11 = 6 experts per token, 10.5 tok/s code, 89.88% held-out. Next: 5 and 4 experts (88.88%, 87.42%),
guesser retrained for the winning expert count.

## Closed: dense matmuls on the cDSP (Hexagon HVX), 12 Dec 2026

Verdict: stopped. On the SD765G cDSP (v66, 2 HVX contexts, no HVX float) neither 4-bit nor 2-bit dense beats the
CPU on the live qkv_gate matrix (12288 x 2048), and running CPU and DSP together on one matrix gains nothing because
they share ~17 GB/s of DRAM. Code stays in the tree, off by default (NORD_HVX unset = live behaviour).

What works and is reusable:
- Polling sync layer: persistent DSP worker spinning on a shared ION control buffer, explicit cache ops both sides.
  Handoff round trip 1.1 us mean, p50 0.9, p99 1.3, max 62 us over 20k jobs (FastRPC null call: 125 us).
- qkv on HVX end to end in the engine, bit-identical to the CPU Q4S kernel (max |cpu-hvx| = 0 at N=1/4/8): DSP
  returns exact int32 block sums, CPU applies the f32 scales with NEON as row groups finish (same FMA order).

Measured, phone screen-off, live dense files, ms per pass (N-bench), skin 37-43 C:

| | N=1 | N=4 | N=8 |
|---|---|---|---|
| live (CPU) | 174.2 / 174.3 | 280.4 / 280.5 | 481.3 / 479.7 |
| HVX qkv 4-bit, all rows on DSP | 177.8 / 178.2 | 288.4 / 289.2 | 508.3 / 509.5 |
| HVX 25% / 40% / 55% of rows, CPU rest concurrently | 174.6 / 178.3 / 182.7 | 289.2 / 295.7 / 295.4 | 485.6 / 489.1 / 486.8 |

DSP qkv job, standalone (2 workers), ms: live CPU qkv is about 1.2 / 1.2 / 1.6 (from lin_proj deltas).

| kernel | N=1 | N=4 | N=8 |
|---|---|---|---|
| 4-bit, vrmpy part only | 0.89 | 0.94 | 2.25 |
| 4-bit, fp32 epilogue on DSP scalar | 0.93 | 1.95 | 4.06 |
| 4-bit, int sums to CPU (shipped path) | 1.09-1.13 | 1.27-1.30 | 2.51-2.57 |
| 2-bit probe (2432 B / 32x256 block, 2.375 bpw), int sums | 0.69 | 1.15 | 2.50 |

Gate for 2-bit (set 12 Dec): DSP qkv >= 1.5x faster than live CPU at N=4 and N=8 (<= 0.80 / 1.07 ms). Failed:
1.04x at N=4, 0.64x at N=8. Even the raw kernel ceiling measured earlier (150 GMAC/s at N=8, no sub-scales, no
cache cleans) would give 1.34 ms at N=8, short of the 188 GMAC/s the gate needs.

Why: HVX reaches ~80-110 GMAC/s on these layouts (about 25% of peak once sub-scale and nibble unpack ops are counted),
the CPU Q4S kernel already does ~125 GMAC/s on qkv at N=8, the exact fp32 epilogue has no vector unit on v66, and the
DSP cannot add throughput beside the CPU when both are bound by the same DRAM.

What would reopen it: a v68+ cDSP (HVX qf32, more contexts), or a workload where the CPU is idle while the DSP runs.

Files: engine/nord/dspglue.c (NORD_HVX, _FRAC, _THREADS, _PF, _CHECK, _PAUSE); engine/dsp/skel/qdsp_skel.c (serve
loop = method 5, job op 1 Q4S, op 2 2-bit probe); engine/dsp/host/qhost.c (`sync`, `q4s` benches, QOP=2).
Logs: /data/nord/spec/phone_ab6.log, phone_ab7.log, phone_ab7f.log.

## Closed: draft trees at a fixed node budget, 12 Dec 2026

Verdict: no tree beats the live MTP chain at equal mean verify N on the host acceptance harness (21 prompts, phone
files, Q2R MTP experts, 128 tok), so no phone gate was run. N >= 4 is compute-bound on the phone, so a tree only
helps if it accepts more tokens per verified row than the chain; it accepts fewer.

Full harness (engine/tree2, tree verify merged into the current engine), tok/pass at mean verify N:

| config | mean N | tok/pass all | code | chat |
|---|---|---|---|---|
| chain pth 0.8 (live) | 3.69 | 2.728 | 3.247 | 2.244 |
| chain pth 0.7 | 4.05 | 2.767 | 3.310 | 2.266 |
| chain + top-2 sibling at the stop, pth 0.9 | 4.22 | 2.732 | 3.275 | 2.237 |
| chain + top-2 sibling at the stop, pth 0.95 | 3.92 | 2.617 | 3.128 | 2.149 |

Quick sweep (code1, c3, c8, t3), EAGLE-2 trees: budget 3 (N 4.00) 2.573 and budget 4 (N 5.00) 2.844 against chain
pth 0.65 (N 4.17) 2.813; adaptive budget 6 pmin 0.2 (N 5.70) 3.030. On chat a tree roughly ties the chain at N ~ 4;
on code the chain wins clearly (3.46 at N 4.16 vs 3.01 at N 4.00). The MTP top-1 is right often enough that a
runner-up sibling rarely saves a pass; the same rows spent on chain depth pay more. Live pth 0.8 is also near the
phone optimum (pth 0.7 adds tok/pass but larger passes; roughly even in ms per token on the N-bench slope).

Code: engine/tree2 (sweep entries "T<budget>:<depth>:<width>:<topk>:<pmin>:<ngbr>:<ngK>" and
"B<chain>:<pth>:<p2min>"). Harness: scratchpad hsweep.sh + sweepsum.py. Logs: /data/nord/spec/hacc/q1.out, q2.out, f1.out.

## 13 Dec 2026, late: what the phone taught us
- r13 live: r12 + guesser retrained at 4 experts + guess chains up to 10. Code 11.88 vs 11.59 tok/s.
- Fewer dense bits do not pay on the SD765G. IQ3/IQ2 dense: 6.3 tok/s (half speed). Q3R dense: 10.6 vs 11.6 (no faster per step, fewer guesses accepted).
- The phone is unpack-bound, not byte-bound. Levers left: less unpacking per step (fewer experts) and more tokens per step (a better guesser).

## 14 Dec 2026: stopped at r13 (11.9 tok/s code, 87.4% held-out same-top, 7.9 GB RAM)
- 3 experts per token lost twice: 11.14 and 11.39 (with its own 3-expert guesser h3b) vs 11.9. Steps are 10% cheaper, but the guesser is right less often.
- More guesser data did not help: 5,663 new thinking-off answers (2.7M tokens, scripts/gen_nothink.py + conv_nothink.py, train-only via MTP_EXTRA_SHARDS) gave val p09 2.061 -> 2.052 after 400 steps. The guesser is capacity-bound, not data-bound.
- Five phone races after r12, one win (+2.5%). 20 tok/s is out of reach on the SD765G with this engine; ~12 is the ceiling we found.
- Idea not tried: a block drafter (DFlash2-style, guesses several tokens in one pass) in place of the serial MTP chain (37 ms of a 305 ms step). Faster chips (SD8 Gen 2 and up) are the real path to 20+.
- Pack can drop ~6.5 GB: the unused old experts in nord-v0-e192.gguf.
