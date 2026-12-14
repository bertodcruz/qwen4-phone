# Prefill speed-up (2026-12-13) — host-tested, NOT yet run on the phone

## What changed (all exact: generated tokens byte-identical to the old build on code1 + t3)
1. **Bigger prefill chunks.** `NORD_MAXT` 16 -> 128 (compile-time max; `--batch` now picks 16..128 and is clamped with a message.
   Before, `--batch 32` made forward() return -1 silently). Verify passes stay <= 16 (`NORD_MAXV`, drafts <= 15).
   What used to block it: expert work buffers sized `[8*MAXT][MAXT]` (e_o alone = 1 GB at 128) -> now packed per slot
   `[8*MAXT]`; `a_ffk[8*MAXT]` ActSets -> one ActBuf per slot; `Act ax/ah[8*MAXT]`, `utok`, `jg` -> static (stack);
   spec-only state (gdn_buf, conv_in) and the logits buffer sized by NORD_MAXV; GPU/HVX offload limited to N <= 16.
2. **GDN sub-chunks at absolute 16-aligned positions.** The chunked GDN's float order depends on grouping, so any
   non-speculative forward runs the recurrence in blocks ending at multiples of 16: a prefill at --batch 64/128 gives
   the same bits as --batch 16, and a prefill resumed from a 16-aligned snapshot the same bits as a fresh one.
3. **No output head on non-final prefill chunks** (logits=NULL): saves one 286 MB vocab-matrix read per chunk.
4. **--serve prompt cache, exact by default.** Snapshots (GDN+conv+PLE state, KV rows, MTP KV + the MTP's last target
   row) at 16-aligned points: end of the previous prompt (last multiple of 16 before n) and inside the system turn.
   A request starting with a snapshot's tokens restores it and prefills the rest (regenerate: <= 16 tokens).
   The old "resume the live post-generation state" path is now opt-in `NORD_CACHE_LIVE=1`: those rows came from verify
   passes (different GDN grouping), so it is not bit-exact. `NORD_NOCACHE=1` disables reuse. `NORD_SERVE_LOG=1` logs.
   "P" now reports the target prefill only and is printed together with the first token; the MTP catch-up runs after.
5. **Old serve was already inexact:** its system-turn snapshot cut the prefill at sp (e.g. 40), not a multiple of 16;
   on t3 that flipped token 20 of the FIRST fresh request vs the bench (1236 vs 4936). Fixed by (2)+(4).
6. **nordchat.c** (source only, binary NOT rebuilt): the OpenAI endpoint memoized the reply ids including the final
   <|im_end|>, then build_prompt added <|im_end|>\n again -> history had a doubled <|im_end|>. Now stripped.
   Thinking is off in nordchat's template (empty <think></think> both in the generation prompt and in history), so
   history reproduces the generated ids exactly; if a client edits/trims a reply, the previous-prompt snapshot still hits.

## Host numbers (x86 box, -t 4, shared & loaded; host kernels are SCALAR, so host time does not drop with batch)
Weights read per prompt token (code1, 251 tok, PREFILLPROF):
| batch | MB/token | distinct experts per layer-call | tokens |
|---|---|---|---|
| 16 old build | ~200 (182 + head 18) | 52 | reference |
| 16 new | 182 | 52 | identical |
| 64 | 74 | 103 | identical |
| 128 | 47 | 132 | identical |
Host prefill time unchanged (~1.3 tok/s, compute-bound scalar code); on the phone the NEON kernels reuse each decoded weight
across tokens, so expect the memory/decode part of the 58 ms/tok to shrink ~2.5-4x; the int8 compute floor (~20-25 ms/tok)
stays. Realistic phone estimate: 1.6-2.3x on fresh prompts — must be measured.
Serve, host, batch 64 (t3 conversation): follow-up of 130 tokens: 95.7 s fresh -> 74.0 s (32 reused; old live path 40.4 s
with 76 reused); third turn 204 tokens: 148 s fresh -> 59.6 s (128 reused); regenerate 204: 8.9 s (192 reused).
Exactness: cached follow-ups (r2, r3), regenerate, live path, fresh batch 64 vs 16: all token-identical, same draft stats.
RAM: work buffers +~45 MB (max RSS 15.86 GB old vs 15.91 GB new on host). Each snapshot: 66 MB fixed (GDN 63) + 20.5 KB
per token target KV + 2 KB/token MTP, only for touched rows: previous-prompt snapshot at 4k tokens ~ 160 MB, system-turn
snapshot (<= 2048 tok) ~ 110 MB. Total worst case ~ +320 MB on the phone.

## Phone test (not run: the phone was owned by another session)
Binary: engine/nord/nord-android-prefill (engine/nord/nord-android is the restored previous build).
Push as e.g. /data/local/tmp/nord/nord-prefill (do not overwrite ./nord while it runs). With the same model args the phone
bench/engine.args uses, run code1 + t3, `--bench 64 --sweep 0:7:1:0:0.9`, once each with `--batch 16`, `--batch 64`,
`--batch 128`, and the old ./nord at `--batch 16`. Pass: the `tokens:` lines are identical in all four; compare
`prompt ... prefill` tok/s. NORD_PROF=1 adds a PREFILLPROF line (ms/token per op). Then set `--batch 64` or `128` in
engine.args (the larger one if it wins; watch MemAvailable/majflt) and check nordchat follow-ups report prompt_cache_n > 0.
Backups of every edited file: engine/bak-prof/*.pre-prefill. Work copy + logs: ~/pfw.
