# Qwen4-35B-A3B on a OnePlus Nord (AC2001): build pipeline

This file lists every step from the upstream checkpoint to the files the phone runs today (config r9, live since
12 Dec 2026 05:17 IST). Each step gives the command as it was run, the host it ran on, the inputs and the outputs.
Everything was checked against the host files, the phone and the session logs on 13 Dec 2026. Anything that could
not be confirmed is marked "(unverified)". Times are IST (UTC+5:30). Sizes are exact byte counts.

History, numbers and closed ideas are in [HISTORY.md](HISTORY.md). The engine's closed experiments are in
[../engine/ROADMAP.md](../engine/ROADMAP.md).

## 0. Machines and paths

| Name | What | Notes |
|---|---|---|
| host | Linux box, 32 cores, one RTX GPU with about 97 GB | `ssh $BOX`. House rule: GPU jobs leave at least 20 GB free (`quant/gpu_wait.sh`); use at most about 16 CPU threads. |
| llama.cpp | build b12973, CUDA 12.8 | `/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973` (call it `$B`; run with `LD_LIBRARY_PATH=$B`) |
| python | torch venv | `/home/admin1/ogad-action/venv/bin/python` (`$PY`). gguf-py comes from `~/nord-llm/llama.cpp/gguf-py`. |
| NDK | Android NDK r30 | `~/Android/Sdk/ndk/30.0.16248370`. Target `aarch64-linux-android29-clang`. |
| phone | OnePlus Nord AC2001 (avicii) | USB adb serial `$SERIAL`; Wi-Fi adb `$PHONE_ADB` (ip:5555); server `http://<phone-ip>:8080` |
| work dirs | | sources in `~/nord-llm` (this repo is a copy of the code and scripts from there); big files in `/data/nord` |

On the phone:
- Engine and weights live in `/data/local/tmp/nord`.
- The trunk gguf is in `/data/local/tmp/q4`.
- The chat server is in `/data/local/tmp/chat`.

## 1. Artifact map (what the phone loads in r9)

The live command line is built by `phone/chat/engine.sh` plus `phone/chat/engine.args` (the r9 sed). It runs from
`/data/local/tmp/nord`:

```
./nord -m /data/local/tmp/q4/nord-v0-e192.gguf \
  --experts qwen4-experts-nvq2-v3hi.nvq --nvq-rank nvq-rank-chat.bin --nvq-hot 192 \
  --mtp nord-mtp2-q8d.gguf --mtp-experts mtp2-exp-q2r.gguf \
  --dense router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf \
  --vocab nord-draft-vocab.bin --cpus 7,6,0,1,2,3 --batch 16 --ctx 4096 --stop 248046 \
  --sweep 0:7:1:0:0.9 --serve
```

The drafting config is read for each request from `/data/local/tmp/chat/draft.cfg`, which holds `0:7:1:0:0.9`. Its
format is `K:mtpk:ngmin:pskip:pth`: no n-gram drafting, an MTP chain of up to 7 tokens, and the chain stops after a
draft token with p < 0.9.

`--dense a,b,c,d`: for each dense tensor, the first file in the list that holds it wins. The engine accepts up to 8
files. Anything not found in these files comes from the `-m` trunk.

| # | Phone file | Bytes | What it is | Produced by |
|---|---|---|---|---|
| 1 | `/data/local/tmp/q4/nord-v0-e192.gguf` | 19,850,276,448 | Trunk gguf. It provides the token embedding (Q4_0), the output head (Q4_0), the per-layer-embedding (PLE/engram) table (IQ4_NL, about 11.5 GB, mmapped from flash), attention k/v, the SSM pieces and every dense tensor not overridden. Its 192 routed experts per layer are **not used** in r9 (the `.nvq` replaces them). | §2.2–2.3 |
| 2 | `qwen4-experts-nvq2-v3hi.nvq` | 8,635,026,256 | All 256 routed experts × 40 layers in NVQ2 (about 2.14 bpw). The hottest 192 per layer are copied into hugepages and the rest are read from flash on use. | §2.5–2.6 |
| 3 | `nvq-rank-chat.bin` | 40,968 | Per-layer expert order, hottest first. Header int L=40, int E=256, then 40×256 int32. | §2.7 |
| 4 | `router-e256.gguf` | 83,888,768 | F32 `ffn_gate_inp` for 256 experts (the trunk was pruned to 192). | §2.4 |
| 5 | `d4-hc.gguf` | 190,229,152 | Hyper-connection matrices `hc_attn_up`, `hc_ffn_up`, `hc_attn_down_inject`, `hc_ffn_down_inject` in IQ4_NL. | §2.8 |
| 6 | `d-qkv-iq4.gguf` | 424,675,360 | `attn_qkv_gate` (30 DeltaNet layers) in IQ4_NL. | §2.9 |
| 7 | `dense-qkv.gguf` | 412,878,880 | `attn_qkv_gate` in the engine's Q4S format. **Shadowed by #6 in r9** (the same tensors come earlier in the list). Kept so the r4 fallback still works. Same size as host `/data/nord/dense-t-qkv.gguf`. | §2.10 |
| 8 | `nord-mtp2-q8d.gguf` | 509,894,432 | MTP head (blk.40, `nextn.*`). Attention, eh_proj and shared expert keep the source Q8_0 bytes; vectors are f32. Its experts are Q4_0, but #9 replaces them. | §2.11 |
| 9 | `mtp2-exp-q2r.gguf` | 251,658,528 | MTP head routed experts (blk.40, 256 experts) in the engine's 2-bit Q2R format. | §2.12 |
| 10 | `nord-draft-vocab.bin` | 131,072 | 32,768 int32 token ids. This is the restricted vocab the MTP drafter scores over. | §2.13 |
| 11 | `nord` → `nord.r9` | 264,296 | Engine binary. sha256 `acd86ecd…5cf`, the same bytes as `nord6`. As of 13 Dec 13:17, `nord` is a symlink to `nord.r9`. | §3 |
| 12 | `/data/local/tmp/chat/nordchat` + `vocab.txt`, `merges.txt`, `vocab.json.gz`, `tok.js`, `index.html`, `screen.html`, `chat.sh`, `engine.sh`, `engine.args`, `draft.cfg` | nordchat 9,062,960 | OpenAI-compatible server and web UI. | §4 |

Weights a porter needs: #1–#10 total **30,358,699,864 bytes (30.36 GB)**. Without the shadowed `dense-qkv.gguf` it is
29.95 GB. The phone has 256 GB UFS 2.1 (220 GB `/data`).

Host-only inputs you also need: the upstream Q8_0 gguf (59.40 GB), the upstream MTP Q8_0 gguf (2.02 GB), and the
imatrix (§2.1). The stage-3 training additionally needs 3×12.66 GB of teacher logits and about 60 GB per fake-quant
gguf.

## 2. Weights, in order

### 2.0 Upstream checkpoint

Hugging Face `unsloth/Qwen4-35B-A3B-GGUF`. The repo id comes from the session's `curl …/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main`
calls and the HF cache tree file. The local download carries no repo-id string, so the match is by file list and
sizes (unverified that it is the same commit).

The local copy is `/data/models/Qwen4-35B-A3B-GGUF/`, downloaded 4 Dec 2026, HF revision
`139730111990ae9f6dee8c4660d15a3b7a127c95`:
- `Qwen4-35B-A3B-Q8_0.gguf`: 59,402,710,432. This is the source for everything below.
- `mtp-Qwen4-35B-A3B-Q8_0.gguf`: 2,018,664,448. This is the MTP head source; a copy also sits in `/data/nord/drafters/unsloth/MTP/`.
- `mmproj-Qwen4-35B-A3B-BF16.gguf`: not used.

The repo also has BF16 (111 GB), Q6_K, Q4_K_M, `imatrix-Qwen4-35B-A3B.gguf` and MTP BF16/Q4_K_M. None of these are
used. The Unsloth UD-IQ2_XXS split in `~/nord-llm/models/UD-IQ2_XXS/` was used only for the stock llama.cpp baseline
and as the source of the tokenizer vocab (§4).

Model facts (gguf arch `qwen4exp`):
- 40 layers: 30 DeltaNet linear-attention and 10 full-attention (every 4th).
- embd 2048; vocab 248,320.
- 256 routed experts with top-8; expert FFN 512; shared expert 512.
- Hyper-connections hc=4.
- PLE table at layer 1.
- MTP block = blk.40.

### 2.1 Importance matrix (host GPU, 11 Dec about 11:45)

```
cd ~/nord-llm/calib
LD_LIBRARY_PATH=$B $B/llama-imatrix -m /data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf \
  -f calib.txt -o qwen4-nord.imatrix -ngl 99 -c 512 -b 512 --chunks 300 --output-frequency 50
```

- Input: `calib/calib.txt` (1,023,495 bytes; log in `calib/imatrix.log`). It is a mix of code, chat and docs. The
  exact assembly command was not found (unverified). Note that it contains text from the owner's private
  repositories (see the secret-scan note at the end).
- Output: `~/nord-llm/calib/qwen4-nord.imatrix`. Only the host copy exists; it is not in this repo.

### 2.2 nord-v0-full.gguf (host CPU, 16 threads, 11 Dec 12:09)

```
cd /data/nord
LD_LIBRARY_PATH=$B $B/llama-quantize --allow-requantize --imatrix ~/nord-llm/calib/qwen4-nord.imatrix \
  --tensor-type 'ffn_gate_exps=iq2_xxs' --tensor-type 'ffn_up_exps=iq2_xxs' --tensor-type 'ffn_down_exps=iq2_xs' \
  --tensor-type 'per_layer_token_embd=iq4_nl' --tensor-type 'hc_=q8_0' --tensor-type 'ffn_gate_inp=f16' \
  --tensor-type 'conv1d=bf16' --tensor-type 'ssm_beta_alpha=q8_0' --tensor-type 'indexer=q8_0' \
  --token-embedding-type q4_0 --output-tensor-type q4_0 \
  /data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf nord-v0-full.gguf Q4_0 16 > quant-v0.log
```

Output: `/data/nord/nord-v0-full.gguf`, 22,031,314,528 bytes. The base type is Q4_0, so every dense matrix not named
above is Q4_0.

### 2.3 nord-v0-e192.gguf: prune to 192 experts per layer (host CPU)

```
python3 ~/nord-llm/tools/prune_experts.py nord-v0-full.gguf ~/nord-llm/calib/qwen4-nord.imatrix nord-v0-e192.gguf 192 --report keep-e192.json
```

The script is `tools/prune_experts.py`. It scores each expert by sqrt(sum of the imatrix `ffn_down_exps` in_sum2),
keeps the top K per layer, and slices both the `*_exps` tensors and `ffn_gate_inp`.

Output: `/data/nord/nord-v0-e192.gguf`, 19,850,276,448 bytes (phone sha256 `9eec6ace…b7b`), plus `keep-e192.json`.

The pruning was made when everything had to fit in RAM. It was kept as the trunk file only because it was already on
the phone. In r9 its experts and routers are overridden. A porter can use `nord-v0-full.gguf` as `-m` instead; that
was not tested on the phone (unverified).

### 2.4 router-e256.gguf: 256-expert routers (host, 11 Dec about 16:55)

```
cd ~/nord-llm/engine/nord
GX_INC=ffn_gate_inp.weight ./tools/gextract /data/nord/nord-v0-full.gguf /data/nord/router-e256.gguf "F32,Q8_0,F16"
```

`tools/gextract` copies matching tensors into a side gguf. It converts to the first allowed type and keeps the
source if the source type is already allowed. Build it with
`gcc -O2 -Wall -o tools/gextract tools/gextract.c gguf.c quant.c -lm`.

Output: 83,888,768 bytes, F32.

### 2.5 NVQ2 v1 experts (host GPU, 11 Dec about 14:30–15:07)

```
cd ~/nord-llm/quant
$PY nvq_convert.py /data/nord/quant/qwen4-experts-nvq2.nvq --fq /data/nord/quant/fq-A.gguf --log logs/nvq2-final.jsonl > logs/nvq2-final.out
```

`nvq_convert.py` and `nvq_core.py` read the routed experts from the upstream Q8_0 gguf and the imatrix. The format is
NVQ2 = V2K4-F16: 2-dim vector quantization with 4-bit codes, chosen per group of 32 pairs from 16 codebooks of 16
entries, with per-row scales. That works out to about 2.13–2.16 bpw. The file holds all 256 experts × 40 layers ×
gate/up/down.

`--fq` also writes the dequantized experts into `fq-A.gguf`. That is a copy of the Q8_0 gguf with the experts
replaced, so llama.cpp can score the result.

Outputs:
- `/data/nord/quant/qwen4-experts-nvq2.nvq`: 8,635,026,256 bytes. Every NVQ2 file has this size.
- `/data/nord/quant/fq-A.gguf`: about 59 GB.

The first byte-exact checks of NVQ2 against the engine kernel used `quant/nvq_ref.py` and `quant/nvq_kernel.c`.

### 2.6 Stage-3 KL-distilled experts v3hi (host GPU, 11 Dec 22:00 to 12 Dec 03:19)

**(a) Teacher logits (host GPU, 11 Dec 21:50–22:00).** `llama-perplexity` on the upstream Q8_0 saves the logits of
100 chunks of 512 tokens from each training text:
- `calib/calib.txt` → `/data/nord/quant/s3/kd-calib.bin`
- `calib/mix/codechat.txt` → `kd-codechat.bin`
- `calib/gen/gencal.txt` → `kd-gencal.bin`

Each file is 12,664,728,820 bytes. Log: `quant/logs/kd-calib.log`, which shows "saving all logits to …kd-calib.bin",
n_ctx 512, batch 2048, 100 chunks. The exact flag spelling was not recovered (unverified); it is the
`--kl-divergence-base OUT -c 512 -b 2048 --chunks 100 -ngl 99` form used everywhere else.

**(b) Trunk to train against, `fq-GLHi.gguf` (host CPU, 12 threads).** This is `llama-quantize` from `fq-A.gguf` to
Q8_0 with these overrides (from `/data/nord/dq/fq-GLHi.qlog`):

| Tensor | Type |
|---|---|
| `attn_qkv_gate` | iq4_nl |
| `hc_attn_up`, `hc_ffn_up`, `hc_attn_down_inject`, `hc_ffn_down_inject` | iq4_nl |
| `attn_q`, `attn_output`, `ssm_out`, `ffn_{gate,up,down}_shexp` | q4_0 |
| `ple_conv1d` | bf16 |

It uses the qwen4-nord imatrix. The result is the phone trunk's dense precision held inside a Q8_0 container.

**(c) Train** (`quant/s3/run_s3hi.sh`, 600 steps, about 94 min):

```
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY s3/train_kd.py \
  /data/nord/quant/qwen4-experts-nvq2.nvq /data/nord/quant/qwen4-experts-nvq2-v3hi.nvq \
  --trunk /data/nord/dq/fq-GLHi.gguf \
  --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin \
  --steps 600 --lr 1e-3 --val-chunks 8 --val-every 100 --log logs/s3hi.jsonl
```

`train_kd.py` keeps the NVQ2 codes fixed and trains the scales and codebooks end to end. The loss is KL against the
Q8 teacher logits through the full model. The model forward is in `s3/nvq_model.py`.

**(d) Score.** Copy `fq-A.gguf` to `fq-v3hi.gguf`, run `nvq_to_fq.py <nvq> fq-v3hi.gguf`, then run `run_kld.sh`,
`run_kld_ho.sh` and `run_kld_ho2.sh` (§5).

Output: `/data/nord/quant/qwen4-experts-nvq2-v3hi.nvq`, 8,635,026,256 bytes (sha256 `da952de1…6871`, recorded in
`/data/nord/chunks/`).

### 2.7 nvq-rank-chat.bin: which experts are hot (host, 11 Dec 18:18)

1. Log router traffic. Run the host engine with `NORD_ROUTELOG=<file>` over 32 chat and code prompts, about 4,064
   tokens in total. The four count files are `g0..g3.cnt`; the prompts are under `scratch/friday/scratchpad/rl/`.
2. Build the rank:
   ```
   T=~/nord-llm/engine/nord/tools/nvqrank     # gcc -O2 -Wall -o tools/nvqrank tools/nvqrank.c gguf.c quant.c -lm
   NVQ_PRIOR=0.02 $T -c /data/nord/quant/nvq-rank-chat.bin -i ~/nord-llm/calib/qwen4-nord.imatrix g0.cnt g1.cnt g2.cnt g3.cnt
   $T -e /data/nord/quant/nvq-rank-chat.bin 192 g0.cnt g1.cnt g2.cnt g3.cnt   # check: cold 2.29% of picks, 7.33 cold experts/token
   ```
   The repo's `tools/nvqrank.c` is the later version with the `-c`/`-i`/`-e` modes. The first version (imatrix
   counts only) produced `nvq-rank-e256.bin`.

Output: 40,968 bytes.

### 2.8 d4-hc.gguf: hyper-connections in IQ4_NL (host, 11 Dec 19:10)

First quantize `/data/nord/dq/q3.gguf` from the Q8_0 source with `llama-quantize` (12 threads, qwen4-nord imatrix,
base Q8_0). Overrides, reconstructed from `q3.log`:

| Tensor | Type |
|---|---|
| `attn_qkv_gate`, `attn_q`, `attn_output`, `ssm_out`, `ffn_*_shexp` | iq3_s |
| `hc_attn_up`, `hc_ffn_up`, `hc_attn_down_inject`, `hc_ffn_down_inject` | iq4_nl |
| `ple_conv1d` | bf16 |

The exact command line was not found (unverified). Then extract the hc tensors:

```
GX_INC=hc_ tools/gextract /data/nord/dq/q3.gguf /data/nord/dq/d4-hc.gguf IQ4_NL
```

Output: 190,229,152 bytes.

### 2.9 d-qkv-iq4.gguf: DeltaNet qkv_gate in IQ4_NL (host, 11 Dec 19:47)

1. `quant/dense/mix2.sh` (via `mkvar.sh`) builds `/data/nord/dense/mix2.gguf` from base `/data/nord/nord-v1d8-full.gguf`
   with `attn_qkv_gate=iq4_nl` among its M2 overrides, and splices in a Q8_0 `ffn_gate_inp`.
   - `nord-v1d8-full.gguf` itself is `llama-quantize` from the Q8_0 source with experts iq3_xxs/iq3_s, PLE iq4_nl,
     `hc_` q8_0, `ffn_gate_inp` f16, conv1d bf16, `ssm_beta_alpha`/`indexer` q8_0, token embedding and output q8_0,
     and base Q8_0.
2. `./tools/gextract /data/nord/dense/mix2.gguf /data/nord/dense-mix2.gguf "IQ4_NL,Q4_1" "per_layer_token_embd"`
   gives 934,599,648 bytes.
3. `GX_INC=attn_qkv_gate tools/gextract /data/nord/dense-mix2.gguf /data/nord/dq/d-qkv-iq4.gguf IQ4_NL`

Output: 424,675,360 bytes.

### 2.10 dense-qkv.gguf (= host dense-t-qkv.gguf): qkv_gate in Q4S (host, 11 Dec about 16:40)

`tools/dquant` requantizes from the Q8_0 source with the imatrix into the engine's own formats (Q4S/Q4T/Q8S). Build:
`gcc -O3 -march=native -fopenmp -Wall -o tools/dquant tools/dquant.c gguf.c quant.c -lm`.

A sibling command from the same session was:

```
./tools/dquant /data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf ~/nord-llm/calib/qwen4-nord.imatrix /data/nord/dense-t-qkv-q4t.gguf "attn_qkv_gate:q4t"
```

`dense-t-qkv.gguf` is the same with `"attn_qkv_gate:q4s"` (unverified, inferred from the file name and size). It was
pushed to the phone as `dense-qkv.gguf`. Output: 412,878,880 bytes. Not used by r9 (shadowed); used by the r4
fallback.

### 2.11 nord-mtp2-q8d.gguf: MTP head (host CPU, 11 Dec 15:25)

```
cd /data/nord/tools
python3 mtp_extract.py /data/nord/drafters/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf /data/nord/nord-mtp2-q8d.gguf 2 dense8 > /data/nord/spec/mtp2_extract.log
```

Arguments 3 and 4: experts as Q4_0 (type 2); `dense8` keeps attention, eh_proj and the shared expert as the source
Q8_0 bytes; hc matrices become Q8_0; vectors are f32. A copy of the log is in `results/spec/mtp2_extract.log`. The
script is host-only in `/data/nord/tools/mtp_extract.py`; it is not in this repo.

Output: 509,894,432 bytes.

### 2.12 mtp2-exp-q2r.gguf: MTP experts in Q2R (host CPU, 11 Dec 16:08)

```
cd ~/nord-llm/engine/nord
gcc -O3 -march=native -fopenmp -Wall -o tools/requant-l tools/requant.c gguf.c quant.c -lm
REQ_L0=40 REQ_L1=41 OMP_NUM_THREADS=16 ./tools/requant-l /data/nord/drafters/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  ~/nord-llm/calib/qwen4-nord.imatrix /data/nord/nord-mtp2-q8d.gguf /data/nord/mtp2-exp-q2r.gguf 2 2
```

`REQ_L0`/`REQ_L1` limit the requant to layer 40. Output: 251,658,528 bytes. Pushed with plain `adb push`.

### 2.13 nord-draft-vocab.bin (host CPU, 11 Dec 14:24)

`/data/nord/spec/corpus.ids` holds the token ids of a drafting corpus (`corpus.txt`; exact contents unverified). The
script builds the vocab like this:
1. Keep every distinct id in the corpus (18,102).
2. Fill up to 32,768 with ids 0..49,999.
3. Force in the specials 248044–248046.
4. Sort and write as int32:

```
python3 - <<'EOF'
import collections, struct
c = collections.Counter(int(x) for x in open('/data/nord/spec/corpus.ids').read().split())
keep = [t for t,_ in c.most_common()]; S = set(keep)
for t in list(range(0, 50000)) + [248044,248045,248046,248047,248048,248049]:
    if len(keep) >= 32768: break
    if t not in S: keep.append(t); S.add(t)
for t in [248044,248045,248046]:
    if t not in S: keep[-1]=t; S.add(t)
keep = sorted(keep[:32768])
open('/data/nord/nord-draft-vocab.bin','wb').write(struct.pack('<%di'%len(keep), *keep))
EOF
```

Output: 131,072 bytes.

## 3. Engine build

Sources are in `engine/nord`. The Makefile defaults to NDK `~/Android/Sdk/ndk/30.0.16248370`.

```
cd engine/nord
make nord-android     # $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang \
                      #   -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-a55 -Wall -Wno-unused-function -DNORD_GPU \
                      #   -I../gpu/third_party/OpenCL-Headers -Wno-deprecated-declarations \
                      #   -o nord-android main.c model.c forward.c kernels.c quant.c gguf.c pool.c draft.c gpuglue.c dspglue.c ../gpuoff/gpuoff.c -ldl -lm
make nord-host        # gcc -O3 -march=native -g (same sources) -lm -lpthread; writes .tmp then renames
make requant          # tools/requant.c, -fopenmp
```

The host tools are built one by one as shown in §2: gextract, dquant, nvqrank, requant-l and expmap.

The live phone binary is `/data/local/tmp/nord/nord.r9` (`nord` links to it), sha256 `acd86ecd2768931b…905cf`, dated
11 Dec 17:40. It is byte-identical to `nord6`.

The repo source is newer: it builds what the phone has as `nord21` (sha256 `7e9db957…1285`). That build carries
default-off experiments: HVX, GPU and `NORD_*` env switches. The r9 numbers in HISTORY.md were measured with
`nord6`/`nord.r9`. That the current source reproduces the r9 output token-for-token is unverified.

`engine/tree/live` and `engine/tree/live2` are source snapshots from 11 Dec 16:42 (the pre-GPU Makefile). A snapshot
of exactly `nord6` was not found (unverified).

Push the engine:

```
adb -s $SERIAL push engine/nord/nord-android /data/local/tmp/nord/nordN
# after gating: on the phone, cp nordN nord (only while the server is stopped)
```

Useful engine environment switches:
- `NORD_ROUTELOG=file` dumps router counts.
- `NORD_COLDLAST`, `NORD_HCCH` and `NORD_GDNC` are perf toggles.
- `KLDBASE`/`REFN` run in-engine KL checks.
- `NORD_HVX`/`NORD_GPU` are closed experiments; leave them unset.

## 4. Push, phone setup and server

**Big files:** `phone/push_chunked.sh FILE /data/local/tmp/nord`.
- Splits into 1 GB parts under `/data/nord/chunks/NAME`.
- Pushes over USB serial `$SERIAL`, falling back to Wi-Fi adb, with 6 tries per part.
- Concatenates the parts on the phone and verifies sha256.
- The trunk goes to `/data/local/tmp/q4/`. Small files go with plain `adb push`.

**Phone tuning:** `phone/tune.sh` (run as root):
- performance governor with min=max on all three policies; ddr and llcc devfreq set to performance.
- `swapoff /dev/block/zram0`, swappiness 1.
- `read_ahead_kb` 32 and scheduler `none` on `sd*`.

On 13 Dec the phone showed governor performance and swappiness 1, but zram0 was **on** (4 GB, 0.44 GB used),
`read_ahead_kb` 32 and the sda scheduler `cfq`. So tune.sh is not fully applied after every boot. It is not on the
phone as a file; run it from the host.

**Chat server:** `engine/chat/nordchat.c`, a static aarch64 binary:

```
$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang -O2 -static -o nordchat nordchat.c
```

`engine/chat/phone-chat.sh push` builds it, gzips `vocab.json`, and pushes `nordchat index.html tok.js vocab.json.gz
vocab.txt merges.txt engine.sh chat.sh` to `/data/local/tmp/chat`. The live `nordchat` has sha256 `a8880aaf…730bab`,
9,062,960 bytes, which matches `engine/chat/nordchat.new` on the host.

Tokenizer files come from the Unsloth UD-IQ2_XXS gguf metadata. A gguf-py dump of `tokenizer.ggml.tokens`/`merges`
gives `vocab.json` (248,320 tokens, 247,587 merges, 276 specials). That is then split into `vocab.txt`/`merges.txt`.
The server applies the Qwen4 chat template and does the byte-level BPE itself.

**Run:**

```
adb shell sh /data/local/tmp/chat/chat.sh start lan   # nordchat -H 0.0.0.0 -p 8080,1234 -d /data/local/tmp/chat
adb shell sh /data/local/tmp/chat/chat.sh server      # headless: force-stop 3rd-party apps, wifi on, no Doze, screen off, start lan
adb shell sh /data/local/tmp/chat/chat.sh stop|status|ui|open
```

How the server runs:
- `chat.sh` moves itself into the root cgroup so the server survives adbd restarts, then `setsid`s nordchat.
- nordchat starts `engine.sh --serve` once and keeps the model resident. `engine.sh` refuses to start if `nord` is
  already running or `HugePages_Free < 8`.
- Ports:
  - 8080 serves the web UI, `/screen`, and `/v1/chat/completions` (SSE), `/v1/models`, `/props` and `/health`.
  - 1234 exposes the same API for Off Grid AI's LAN scan, which looks for LM Studio-style servers.
- Without `lan` it binds 127.0.0.1:8080 only.
- nordchat reads `/sys/class/thermal/thermal_zone25/temp` (CPU) and `thermal_zone93` (skin) for the stats panel.

**Config changes:** edit `engine.args` and `draft.cfg` on the host and push them. Keep the previous file as
`engine.args.prev-*`. Then `chat.sh stop; chat.sh start lan`. `draft.cfg` is re-read for every request.

## 5. Quality check

All checks compare against the upstream Q8_0 logits with `llama-perplexity --kl-divergence` at `-c 512 -b 2048
-ngl 99`, after `gpu_wait 37`. Each script prints Mean PPL(Q), Mean KLD, Same top p and 99% KLD.

| Script | Text | Base logits | Q8 PPL |
|---|---|---|---|
| `quant/run_kld.sh M NAME T` | `calib/eval.txt` (60 chunks) | `/data/nord/q8-logits.bin` (7.6 GB) | 4.11 |
| `quant/run_kld_ho.sh M NAME T` | `calib/heldout/ho60.txt` | `/data/nord/quant/ho60-q8-logits.bin` (9.6 GB) | 2.167 |
| `quant/run_kld_ho2.sh M NAME T` | `calib/heldout2/ho2.txt` | `/data/nord/quant/ho2-q8-logits.bin` (4.8 GB) | 3.023 |

- **`run_kld.sh`** is the main dev metric.
- **`run_kld_ho.sh`** is the gate. ho60 is the first 62,000 bytes each of `heldout/code.txt` and `heldout/chat.txt`,
  text never used for calibration or training. **Ship bar: same-top-token ≥ 80% (lowered from 88% on 13 Dec 2026 to trade quality for speed toward 20 tok/s).**
- **`run_kld_ho2.sh`** covers unrelated text: code, docs and prose written after training. Bar: at most 1 point
  below the live build.

llama.cpp cannot run the engine's formats, so a phone build is scored through a Q8_0 "fake-quant" stand-in.
`quant/s3/run_fq_r9.sh` does this:
1. Copy `fq-A.gguf`.
2. `OVR=router-e256,d4-hc,d-qkv-iq4 s3/mk_fq_phone.py` writes the phone trunk values into it.
3. `nvq_to_fq.py` writes the experts.
4. The three scripts above score it.

r9 scores (logs `quant/logs/kld*-r9v3hi.log`):

| Text | PPL | KLD | Same top |
|---|---|---|---|
| eval | 4.465 | 0.235 | 80.9% |
| held-out | 2.177 | 0.196 | **90.46%** |
| ho2 | 3.234 | 0.356 | 83.57% |

## 6. Speed gate

`engine/gate/srv_gate.sh A B`:
- Pushes `engine.args.<cfg>` for each config and restarts the LAN server.
- Warms up with `hi.json`, then runs prompts `code1 g1 g3 g5 g7 g13 t1 t3` at 256 tokens each through the real HTTP
  path.
- Order A B A B, cooling to skin below 35 °C (`thermal_zone93`) between configs, and stopping above 46 °C.
- Reports the code mean tok/s and tok/pass, plus t1 and t3. Leaves A live.

`engine/gate/cfg_gate.sh` does the same for `draft.cfg` values and restores the original afterwards.

Ship rule used so far: code mean not worse than live, and no quality bar broken. A quality-only upgrade (r9) may ship
at equal speed.

Run both screen-off, with the phone on its cooler, at a normal battery level. Low battery cuts speed.

r9 results:
- vs r4 (12 Dec 04:27): code 8.76 vs 8.67.
- draft.cfg `0:7:1:0:0.9` vs `0:3:1:0:0`: code 9.21 vs 9.05, t1 10.29 vs 9.76, t3 7.57 vs 6.45.

## 7. Porting to another phone

These are the knobs that depend on the device, how each was set for the Nord, and what to measure on a new phone.

**1. Kernel with 1 GB hugepages and root.** The engine `mmap`s its arena with `MAP_HUGETLB|MAP_HUGE_1GB` and falls
back to normal pages.
- With normal pages, the same model loaded in 63 s instead of 15 s (engine logs). The decode-speed effect of
  hugepages alone was not isolated (unverified).
- Nord: LineageOS 24.0-20261209 (Android 17) kernel 4.19 rebuilt with `/data/nord/kernel/build.sh` in Docker.
  - Config: `lito-perf_defconfig` + `vendor/avicii.config` + `nord-llm.config` (`CONFIG_HUGETLBFS=y`,
    `CONFIG_HUGETLB_PAGE=y`, THP off).
  - Toolchain: `LLVM=1` clang, `-j24`.
- `boot/repack.sh` puts the Image.gz into the stock LineageOS boot.img with magiskboot. It appends
  `default_hugepagesz=1G hugepagesz=1G hugepages=8` to the cmdline.
- It was **started with `fastboot boot nord-hp-small.img`** (11 Dec 13:30), not flashed: no `fastboot flash boot` was
  found. The phone has stayed up since then (uptime 47.7 h on 13 Dec 13:10).
  - A reboot returns to the stock kernel with no hugepages. Re-run `fastboot boot`, or flash the image if you want it
    to persist.
- Root: Magisk v31.1 (the APK is in `~/nord-llm/apks`) plus `adb root` on LineageOS. Root is needed for tune.sh,
  hugepages, governors and the cgroup move.

**2. RAM → hugepage count → `--nvq-hot`.**
- Nord: 12 GB (MemTotal 11.62 GB), 8×1 GB hugepages.
- The r9 arena uses 8.53–8.57 GB huge plus 0.38–0.50 GB normal. That holds the hot experts (192/256 × 8.64 GB ≈ 6.5
  GB), the repacked dense tensors and the MTP head.
- The PLE table (about 11.5 GB) and cold experts stay mmapped from flash through the page cache.
- Rule of thumb, not tested on another phone: hugepages ≈ RAM − 4 GB (Android, the UI and the page cache for PLE
  need the rest). Then pick `--nvq-hot` as the largest value whose arena fits.
- Each step of 16 experts per layer ≈ 0.54 GB.
- At 192 on chat traffic, 2.3% of picks are cold (7.3 cold experts per token). Measured cold-expert reads on the phone
  were 19–46 per token depending on prompt, with page faults at 0.5–1.3 per token.
- With 8 GB of RAM, expect about 4 hugepages and `--nvq-hot` about 64–96. Unverified; measure cold experts per token
  with the bench line.

**3. `--cpus`.**
- Nord (SD765G): cpu7 A76 at 2.4 GHz, cpu6 A76 at 2.208 GHz, cpu0–5 A55 at 1.8 GHz.
- Live: `--cpus 7,6,0,1,2,3`. Big cores first; cpus 4 and 5 are left to the Android UI and nordchat.
- The little cores are needed for memory bandwidth: one core cannot saturate the 17–19 GB/s measured. Stock llama.cpp
  went from 3.3 tok/s on 2 threads to 3.6 on 8.
- On a new SoC, list the cores fastest first and test with and without the last two littles.

**4. Build flags.**
- `-march=armv8.2-a+dotprod+fp16 -mtune=cortex-a55`. The kernels need dotprod. On an ARMv9 SoC, keep the march (or
  raise it) and retune.

**5. Page size.**
- Nord: 4 KB (`getconf PAGESIZE` 4096). The 1 GB hugepages are separate from this.
- A 16 KB-page kernel would change mmap alignment for the cold-expert and PLE reads (untested).

**6. Thermal zone.**
- Nord: skin = `/sys/class/thermal/thermal_zone93/temp` (type `skin-therm`); CPU = `thermal_zone25`.
- Zone numbers differ per phone: find one with `for z in /sys/class/thermal/thermal_zone*; do echo $z $(cat $z/type); done`.
- Update `srv_gate.sh`, `cfg_gate.sh`, `phone/prof/*.sh` and `nordchat.c` (line ~457).
- Gate limits: cool to below 35 °C (gates) or 38 °C (prof) before each run; stop above 46 °C.
- A clip-on cooler was fitted at about 16:25 on 11 Dec, and speed figures after that assume it.

**7. Storage speed.**
- Nord: UFS 2.1, 256 GB. A streaming-only design (all experts from flash) was capped at about 5–6 tok/s by the plan's
  math, which is why the hot experts are kept in RAM.
- `read_ahead_kb` is set to 32 so that cold-expert reads do not pull in large readahead windows.
- On UFS 3.x more cold experts are affordable, so a lower `--nvq-hot` can be traded for RAM.
- adb push measured 32.9 MB/s over USB for one file, so the 30 GB push takes roughly 15–20 min with
  `push_chunked.sh` (estimate).

**8. Memory bandwidth.**
- Nord: LPDDR4X, measured 17–19 GB/s (about 15 GB/s practical). Each decode step reads about 1.8 GB at N=1.
- The engine is bandwidth-bound at N=1 and compute-bound from N about 4 (N=1 176.8 ms, N=8 540.8 ms). That balance
  sets the best drafting depth: re-run `cfg_gate.sh` with `0:3`, `0:7 pth 0.8` and `0:7 pth 0.9` on a new phone.

**9. GPU and DSP.**
- Not used. The Adreno 620 OpenCL path was slower (8.97 vs 9.46 tok/s). The Hexagon 696 (v66) HVX path was slower
  (ROADMAP).
- Both may be worth re-testing on a v68+ DSP or a newer Adreno.

**10. Phone state.**
- Keep the server headless (`chat.sh server`), with Doze disabled. Wi-Fi adb on 5555 for gates; USB for big pushes.
