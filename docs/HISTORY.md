# History: Qwen4-35B-A3B on the OnePlus Nord, 11–13 Dec 2026

This is a dated record of what was tried, what shipped and what was closed, with the numbers. Times are IST; a
leading "~" means the time is approximate (taken from session messages, not file times). How to
rebuild each file is in [PIPELINE.md](PIPELINE.md). The full write-ups of the two biggest closed engine ideas (cDSP
HVX, draft trees) are in [../engine/ROADMAP.md](../engine/ROADMAP.md). They are summarized here, not repeated.

## How to read the numbers

**Speed.** "code" is the mean tok/s of the code prompt(s) in `srv_gate.sh`. "t1" and "t3" are the chat prompts. "chat"
is the chat prompt mean. Speed is decode tok/s on the phone, screen off, through the real server unless the entry
says "bench". Numbers taken at different times are not strictly comparable: the cooler, the battery level, the
drafting config and the gate prompts all changed during the work. Compare within one gate run.

**Quality.** Each figure is PPL / KLD / same-top-token against the upstream Q8_0, on one of three texts:
- "eval": `calib/eval.txt`, Q8 PPL 4.11.
- "held-out": `ho60.txt`, Q8 PPL 2.167, ship bar ≥ 80% same-top (88% until 13 Dec 2026).
- "ho2": `ho2.txt`, unrelated text, Q8 PPL 3.023.

## Starting point (11 Dec morning)

**Goal.** The owner asked for Qwen4-35B-A3B on the Nord at 100 tok/s.

**Phone.** The phone was revived and wiped, then set up as follows:
- LineageOS 24.0-20261209 (Android 17) flashed: dtbo, vbmeta and recovery about 12:01, then the ROM.
- Magisk v31.1 root.
- Atomic Chat builds were excluded at the owner's request.

**Ceiling math** (`research/2026-12-11-nord-plan.md`). A token touches about 1.01 B routed parameters. Streaming those
from UFS 2.1 caps decode at about 5–6 tok/s. Fully RAM-resident at 2 bits, the ceiling is about 12–19 tok/s from
15–19 GB/s of DRAM bandwidth. So 100 tok/s was out of reach on this phone; the work aimed at the RAM-resident ceiling.

**Existing tools judged unusable:**
- TensorFold
- omko QNN
- llama.cpp Hexagon backend (needs v68+)
- Adreno OpenCL backend (needs 8 Gen 1+)

## 11 Dec

| Time | Event | Numbers |
|---|---|---|
| ~11:45 | imatrix from the Q8_0 on `calib.txt` (300 chunks) | |
| 12:09 | `nord-v0-full` (experts IQ2_XXS/IQ2_XS, dense Q4_0) and the pruned `nord-v0-e192` | |
| ~12:30 | First quality sweep: expert pruning hurts. All 256 experts kept from here on (the e192 file stays only as the trunk). | See the table below |
| ~13:00 | Stock llama.cpp, v0, on the phone | 3.3 tok/s (2 threads), 3.6 (8), best 3.76; prefill 10.6 tok/s. Membw 17–19 GB/s, and the little cores are needed to reach it. |
| 13:30 | Custom 4.19 kernel with 8×1 GB hugepages, started with `fastboot boot` | |
| 14:16 | **Custom engine `nord`, first run**, all in hugepages | 4.72 tok/s (path 3.59 → 4.24 → 4.60 → 4.72). One step reads 1.79 GB in 211.7 ms; load 11 s. |
| 14:24 | 32k draft vocab, first MTP head (`nord-mtp-q4`, all Q4_0) | |
| ~15:00 | Q2R 2-bit experts | 5.66 tok/s |
| 15:09 | MTP drafting | chat 6.97, code 7.76 |
| ~15:07–15:25 | NVQ2 expert format chosen (see the table below) | Experts about 27 ms per token vs 50 ms before (the baseline format is unverified). |
| 15:25 | MTP head `nord-mtp2-q8d` (attention and shared expert kept at source Q8) | |
| 15:43 | New MTP head live | chat 6.84 → 7.61, code 8.31; MTP-3 code 9.02 (bench) |
| 16:08 | MTP experts in Q2R (`mtp2-exp-q2r`) | |
| ~16:25 | Clip-on cooler fitted | |
| ~16:40 | `qkv_gate` in Q4S as a `--dense` side file | t1 6.25 → 8.25; prefill 9.5 → 14.6 tok/s; KL 0.860 → 0.845 (48 positions) |
| **16:49** | **Shipped**: Q2R experts (e192), MTP2 head + Q2R MTP experts, qkv Q4S. Saved later as `engine.args.prev-1800`. | code 10.49 / 10.54, chat 7.14; follow-up first token 0.45 s |
| 16:55 | 256-expert routers extracted (`router-e256`) | |
| **17:41** | **Shipped**: all 256 experts in NVQ2, hottest 192 per layer in hugepages, the rest from flash (`prev-1822`). Slower, but much closer to Q8. | code 9.20, t3 6.84; KL 0.628 vs 0.860; 12% of expert picks cold with the imatrix rank |
| 18:18 | Rank of hot experts from logged chat/code router traffic (`nvq-rank-chat`) | Cold picks 2.29%, 7.33 cold experts per token |
| **18:22** | **Shipped**: NVQ2 v2 (GPTQ re-encode) + chat rank (`prev-1845`, r2) | 9.42 / 6.65; cold reads halved |
| **18:49** | **Shipped r3**: v2 + drafting MTP-7, stop below p 0.8. The server had been on MTP-1 + n-gram (`4:1:3`). | t1 9.77, t3 7.37, code edit 9.84; server code 9.45 / 9.54 |
| **18:54** | **Shipped r4**: back to NVQ2 v1. The held-out set showed v2 worse on code/chat (90.4% v1 vs 89.5% v2). | Kept as `engine.args.r4-fallback` |
| 19:10 | `d4-hc` (hyper-connections IQ4_NL) built; staged as **r5** ("H") at 19:32 | H measured about +9% on code screen-on. It was held for a retest at normal power; no gate result was found (unverified). |
| 19:47 | `d-qkv-iq4` built (r6 "HI" = H + qkv IQ4_NL) | |
| 21:00–22:00 | Held-out set 2 (`ho2`) written; teacher logits for stage-3 distillation saved (3 × 12.7 GB) | |
| 22:04 | Stage-3 (KL distillation of NVQ2 scales and codebooks through the full model) smoke test | |

## 12 Dec

| Time | Event | Numbers |
|---|---|---|
| 03:08 | r8 staged = r4 with stage-3 v3a experts | code 8.72 at the gate. Not shipped. |
| 03:19 | v3hi done: 600 steps against the HI trunk, 94 min | held-out 90.8%, eval 4.399, ho2 84.4% (fake-quant) |
| 03:22 | r6 (HI trunk + v3hi experts) assembled; r7 = HI + MTP head re-fit on HI | r7 9.03 / 9.02 vs live 9.14 / 9.21. Not shipped. |
| 04:27 | Gate: r9 (= r6 config, final) vs r4 | code 8.76 vs 8.67 (+1%), t1 9.22 vs 8.34, t3 6.35 vs 6.56 |
| **05:17** | **Shipped r9**: HI trunk (`d4-hc` + `d-qkv-iq4`) + v3hi experts. It shipped as a quality upgrade at equal speed. | Phone-exact quality (see the table below) |
| ~06:00 | Profile of r9 | code 119.7 ms/token: dense 40%, experts 38%, GDN/attention 9%, MTP drafting 9% |
| 07:16 | A leftover `draft.cfg` (`0:3:1:0:0`, now `draft.cfg.prev-mtp3`) had been overriding the `engine.args` drafting, so the server ran MTP-3. It was replaced with `0:7:1:0:0.9` (MTP-7, stop below p 0.9). | code 9.05 → 9.21, t1 9.76 → 10.29, t3 6.45 → 7.57; live code check 9.72. pth 0.9 vs 0.8: +1.9% code, +6% chat. |
| 07:16–08:20 | Engine experiments `nord13`–`nord21` (cold-last ordering, hc_mix, GDN chunking, HVX/GPU switches) | `hc_mix` fix estimated at 4–5% (12 Dec ~07:57). Result not recorded (unverified). None of these binaries is live. |
| 07:37–08:15 | MTP head retrain h1 | p09 acceptance −4%. Stopped. |

## 13 Dec

- MTP head retrain h2 (greedy-target training) is running on the host GPU: step 260 at 13:12, p09 2.21 / code 3.10 /
  chat 1.52 tok/pass (val). No phone gate yet.
- `router-e256-q8.gguf` (22 MB, Q8 routers) is built; its score is pending.
- The phone still runs r9 with `draft.cfg` `0:7:1:0:0.9`. `nord` became a symlink to `nord.r9` at 13:17.

## Quality tables

Early sweep, eval PPL / same-top. All rows are llama.cpp formats.

| Build | Eval |
|---|---|
| Upstream Q8_0 | 4.11 / 100% |
| 2-bit experts, 256 | 4.85 / 78.7% |
| 2-bit experts, e192 | 4.94 / 78.6% |
| 3-bit experts, e160 | 4.62 / 83.2% |
| v1d8 (dense 8-bit, experts IQ3, 256) | 4.26, KLD 0.079 |
| v1d8 e160 | 4.43, KLD 0.143 |

Expert format, eval PPL (dense at Q8):

| Format | bpw | Eval PPL |
|---|---|---|
| IQ3 mix | 3.19 | 4.249 |
| IQ2_S | | 4.385 |
| IQ2_XS | | 4.487 |
| V2K4 | | 4.670 |
| IQ2_XXS | | 4.694 |
| **NVQ2** | 2.14 | **4.466**, KLD 0.214, same-top 82.0% |

Dense precision sweep, KLD change vs dense Q8:

| Change | ΔKLD |
|---|---|
| Output head 4-bit with top-32 recheck | about 0 |
| hc 4-bit | +0.10 |
| hc Q4_1 | +0.004 |
| qkv_gate IQ4_NL | +0.004 |
| Router Q8 | about 0 |
| top-7 experts | +0.027 (rejected) |
| top-6 experts | +0.087 (rejected) |

Mix1 eval PPL: 4.265.

Held-out same-top-token (fake-quant stand-ins, `quant/logs/kldho-*.log`):

| Build | Held-out | ho2 |
|---|---|---|
| Old phone build (r4-era, `phv1`) | 89.0% | 81.9% |
| Dense GL trunk, v1 experts ("live dense") | 89.64% | 82.87% |
| H (hc IQ4_NL) | 89.30% | 82.19% |
| HI (hc + qkv IQ4_NL) | 89.44% | 82.51% |
| v1 experts, Q8 trunk | 90.36% | |
| v2 experts, Q8 trunk | 89.47% | |
| v2b experts, Q8 trunk | 91.59% | 83.4% (vs v1 84.0%, so closed) |
| v3a experts, Q8 trunk | 91.44% (PPL 2.142; eval 4.297) | 85.5% |
| HI + v3hi | 90.83% (eval 4.399) | 84.4% |
| **r9, phone-exact** | **90.46%** (PPL 2.177; eval 4.465 / 80.9%) | **83.57%** (PPL 3.234) |

r9 vs the old phone build: eval 4.465 vs 4.715 (80.9% vs 78.9%), held-out 90.5% vs 89.0%, ho2 83.6% vs 81.9%.

## Releases

r1 is not recorded under that name in any file or log found (unverified). The later names come from the staged
`engine.args.rN` files.

| Release | When | What | Speed at the time |
|---|---|---|---|
| (prev-1640) | 11 Dec ~15:45 | e192 Q2R experts, MTP2 head Q8 dense | chat 7.61, code 8.31 |
| (prev-1800) | 16:49 | + Q2R MTP experts, qkv Q4S | code 10.49 |
| (prev-1822) | 17:41 | all 256 NVQ2 v1, hot 192 (imatrix rank), routers e256 | code 9.20 |
| r2 (prev-1845) | 18:22 | NVQ2 v2 + chat rank | 9.42 / 6.65 |
| r3 (prev-v2) | 18:49 | r2 + MTP-7 pth 0.8 | Bench sweep: t1 9.77, t3 7.37, code 9.84. Server code 9.45 / 9.54 in the r3/r4 window. |
| r4 | 18:54 | r3 with v1 experts. Live until r9; now `engine.args.r4-fallback`. | 8.67 at the 12 Dec 04:27 gate (lower battery) |
| r5 (H) | staged 19:32 | r4 + `d4-hc` | About +9% code screen-on (early test). Not shipped. |
| r6 (HI) | staged 12 Dec 03:22 | r5 + `d-qkv-iq4`, v1 experts | 9.00 / 9.01 vs live 9.00 / 9.13; acceptance 3.32 → 3.16 tok/pass. Not shipped alone; became r9's trunk. |
| r7 | 12 Dec | r6 + MTP head re-fit on HI | 9.03 / 9.02 vs 9.14 / 9.21. Not shipped. |
| r8 | 12 Dec 03:08 | r4 + v3a experts | code 8.72. Not shipped. |
| **r9** | **12 Dec 05:17** | r6 + v3hi experts. **Live.** | code 8.76 at the gate; 9.21 with `draft.cfg` 0.9; live check 9.72 |

## Closed ideas

| Idea | Result | Why closed |
|---|---|---|
| Expert pruning (e192/e160) | eval 4.94 vs 4.85 at 2 bits; 4.62 at e160/3-bit | Every pruned expert costs quality. Keep all 256 and stream the cold ones from flash instead. |
| Expert skipping (drop low-weight picks) | top-1 agreement 85 → 74% | Too large a quality loss. |
| Top-7 / top-6 routing | +0.027 / +0.087 KLD | Over the quality budget. |
| NVQ2 v2 (GPTQ re-encode) | held-out 89.5% vs 90.4% (v1) | Worse on held-out code and chat. Reverted at 18:54. |
| NVQ2 v2b | ho2 83.4% vs 84.0% | Better on held-out, worse on unrelated text. |
| 2-bit qkv_gate (d1) | −1.6 points held-out, −3.7 on ho2; flat or slower at N ≥ 4 | Quality loss with no speed gain. |
| GPU (Adreno 620 OpenCL) qkv offload | 8.97 vs 9.46 tok/s | Shares DRAM bandwidth with the CPU; slower. |
| cDSP (Hexagon v66 HVX) dense matmuls | No gain at N = 1/4/8 | The v66 DSP has no HVX float, and the DSP and CPU share ~17 GB/s. Full write-up in ROADMAP. |
| Draft trees | No tree beats the chain at equal verify N | N ≥ 4 is compute-bound, so a tree must accept more tokens per verified row than the chain; it accepted fewer. Full write-up in ROADMAP. |
| n-gram drafting on code | No gain over MTP | — |
| HI trunk with v1 experts (r6) | 9.00 / 9.01 vs 9.00 / 9.13 | Lower acceptance. Kept only as part of HI + v3hi (r9). |
| MTP head re-fit on HI (r7) | 9.03 / 9.02 vs 9.14 / 9.21 | Slower. |
| Draft "guesser" training | +2% | Below the 5% bar to ship. |
| Expert training with an MTP-acceptance loss (v3m05/v3m20) | Acceptance fell | Stopped. |
| MTP head retrain h1 | p09 −4% | Stopped; h2 is running. |
| UFS streaming of all experts | Ceiling about 5–6 tok/s | Replaced by hot experts in hugepages. |

## Where the time goes (r9, code, 119.7 ms/token)

| Part | Share |
|---|---|
| Dense | 40% (lin_proj ~21 ms/pass, hc_mix ~14 ms/pass, head ~9.5 ms/pass) |
| Routed experts | 38% |
| GDN + attention | 9% |
| MTP drafting | 9% |

The engine ceiling with perfect draft acceptance was estimated at about 17 tok/s. Open leads as of 13 Dec:
- The hc_mix fix (~4–5%).
- The h2 MTP head.
- Q8 routers.
