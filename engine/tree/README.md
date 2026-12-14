# Tree speculative verification for nord (Qwen4-35B-A3B)

One verify pass checks a tree of draft tokens instead of one chain. Greedy-exact: the output is identical to plain
greedy decoding (proved on the host, below).

Files here:
- `nord/` is a copy of `engine/nord` (snapshot 11 Dec 15:45) with the change applied; `orig/` is the untouched snapshot.
- `tree.patch` is `diff -u orig nord` (forward.c, nord.h, draft.c, draft.h, main.c, Makefile).
- `run_host_tests.sh` is the host proof and acceptance bench; `prompts/*.ids` are prompts8.json tokenized; `runs/` holds the logs.

## Design

A pass gets `N` rows: row 0 is the pending token (the root), every other row is a draft token with a parent row
`par[i] < i` (topological order). `Tree` (nord.h) carries `par`, `dep` (depth), and a 64-bit ancestor-or-self mask
`vis` per row; `tree_finish()` fills it. Set `st->tree` and `st->spec` before `forward()`; all logits come back.

| part | what the tree changes |
|---|---|
| full attention (10 layers) | row `t` is roped at `n_past + dep[t]`, writes KV slot `n_past + t`, attends to all committed slots plus the slots in its `vis` mask. Masked slots are skipped, so the softmax sums the same values in the same order as a chain does (bit-identical). |
| DeltaNet recurrent state (30 layers) | the delta rule updates each of the S=128 value rows of a head's 128x128 state independently. `gdn_unit` already runs per (head, row block); in tree mode each row keeps N copies of that one 512-byte row on the stack, and node `t` steps a copy of its parent's row. No N-sized state ever exists. |
| DeltaNet short conv (k=4) | node `t`'s window is its 3 nearest ancestors, then the conv state; the state is not shifted during the pass. |
| PLE (n-gram hash embeddings + conv over every 3rd row) | n-gram hashes use the node's ancestor tokens; the conv reads ancestors' normalized rows, then the state. |
| MoE, hyper-connections, head | per token, unchanged. Weights are read once for all N rows. |

Commit (`spec_commit_tree`): the accepted path `path[0..a)` (root first, increasing) is compacted into rows/slots
`0..a)`: KV slots of the 10 attention layers, the DeltaNet replay rows (`gdn_buf`), `h_out` (MTP input), `tok_hist`;
conv and PLE state are rebuilt from the saved state plus the path's inputs. The DeltaNet state itself keeps the
engine's lazy scheme: the accepted rows are replayed into the 60 MB state at the start of the next pass, so the state is
still read and written once per pass, exactly as in plain decode.

Acceptance: start at the root, take the target's argmax, move to the child with that token if there is one, repeat.
Every visited row is kept and emits one token (the last one is the bonus token), so tokens per pass = path length.

### Drafting the tree (`draft_tree`, draft.c)

1. N-gram / prompt lookup: up to `ngbr` distinct continuations (most recent match of the longest suffix first, then
   older matches, then shorter n-grams), `ngK` tokens each, merged into a trie.
2. MTP head, EAGLE-2 style: the root's top-k from the MTP catch-up; at each depth the `width` likeliest candidates
   (by path probability = product of draft probs) are run through the MTP head **as one batch** (a tree batch on the
   MTP's attention layer with its own `vis` masks, KV slots `P+1..`), and their top-k children become the next level.
   Then the `budget` likeliest candidates overall are kept (closed under parent), merged into the trie with the
   n-gram branches. MTP cost per pass = depth batched calls, the same count as an MTP chain of that length.

Config in bench mode: `--sweep "0:0,T<budget>:<depth>:<width>:<topk>:<pmin>:<ngbr>:<ngK>"`.

## Memory

Measured model dims: DeltaNet state 32 heads x 128 x 128 fp32 = **2 MiB per layer** (60 MiB for 30 layers); conv state
3 x 8192 fp32 = 96 KiB per layer; KV 2 heads x 256 fp16 x (K,V) = 2 KiB per token per attention layer.

- Option (a), a full state copy per node: N x 63 MiB = **1.0 GB at N=16, 2.0 GB at N=32**. Over budget, and it would
  add N x 63 MiB of memory traffic per pass. Not used.
- What this patch does: **0 bytes** of extra recurrent state. Per worker thread, N x 512 B of stack (16 KiB at N=32).
  The conv and PLE windows read rows the engine already keeps for chain spec (`conv_in`, `ple_norm`). KV for tree rows
  uses the N slots after `n_past`, as the chain does.
- The only real cost is raising `NORD_MAXT` from 16 to 32 (needed for trees over 15 drafts). The buffers that scale
  with it grow by about 145 MB: `W.e_o` 17 -> 67 MB (it reserves MAXT rows for each of 8*MAXT expert slots; packing
  expert rows by offset would make it 2 MB), `gdn_buf` 32 -> 63 MB, `conv_in` 16 -> 32 MB, logits 16 -> 32 MB,
  `W.e_g`/`W.e_u` 4 -> 17 MB each, MTP all-row logits 4 MB. A 15-node tree runs with `MAXT=16` and costs nothing extra.
