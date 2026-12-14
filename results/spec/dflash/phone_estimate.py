"""Per-pass bytes / FLOPs / time for the DFlash2 drafter on a phone at a given bandwidth.
Param counts are read from the RadixArk safetensors header (exact)."""
import json, struct
f = open("/data/nord/drafters/RadixArk-Qwen4-35B-A3B-Dflash2/model.safetensors", "rb")
n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); h.pop("__metadata__", None)
num = lambda s: eval("*".join(map(str, s))) if s else 1
P = {k: num(v["shape"]) for k, v in h.items()}
layers = sum(v for k, v in P.items() if k.startswith("layers."))
fc = P["fc.weight"]
sel_tables = P["candidate_selector.predecessor_codebook"] + P["candidate_selector.successor_codebook"]
sel_hidden = P["candidate_selector.hidden_projection.weight"]
norms = P["hidden_norm.weight"] + P["norm.weight"]
total = sum(P.values())
V, D = 248320, 2048
head_full, head_32k = V * D, 32768 * D
B = 8  # block
BW = 13e9
bits = {"Q8_0": 8.5, "Q6_K": 6.5625, "Q4_K": 4.5}
print(f"params total {total:,}  layers {layers:,}  fc {fc:,}  selector tables {sel_tables:,}  selector hidden {sel_hidden:,}")
print(f"target lm_head (shared, full vocab) {head_full:,}; reduced 32k head {head_32k:,}")
dense = layers + fc + sel_hidden  # weights streamed fully every pass
for q, b in bits.items():
    store = (total) * b / 8
    store_32k = (dense + 2 * 32768 * 256 + head_32k) * b / 8
    pass_dense = dense * b / 8
    for hname, hp in (("full head", head_full), ("32k head", head_32k)):
        byts = pass_dense + hp * b / 8
        print(f"{q}: drafter file {store/1e6:.0f} MB (own head-less); with 32k head+tables {store_32k/1e6:.0f} MB | "
              f"per pass {hname}: {byts/1e6:.0f} MB -> {byts/BW*1e3:.1f} ms @13GB/s")
fl_dense = 2 * (layers + sel_hidden) * B
fl_fc = 2 * fc * 4   # fc only on newly accepted context tokens (~AL per pass); 4 assumed
attn = 5 * B * 2048 * 16 * 128 * 2 * 2
print(f"FLOPs per block of {B}: layers {fl_dense/1e9:.2f} G, fc(4 ctx tok) {fl_fc/1e9:.2f} G, attn@2048 ctx {attn/1e9:.2f} G, "
      f"full head {2*head_full*B/1e9:.2f} G, 32k head {2*head_32k*B/1e9:.2f} G")
