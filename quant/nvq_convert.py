#!/usr/bin/env python3
"""NVQ2 converter: Qwen4-35B-A3B routed experts -> V2K4-F16 format (2-dim VQ, 4-bit codes, 16 codebooks of 16 entries,
one 4-bit scale + 4-bit codebook id per 64 weights, fp16 row scale).  bpw = 2 + 8/64 + 16/K  (2.133 gate/up, 2.156 down).

Writes
  OUT.nvq          expert side file for the nord engine (layout below)
  --fq TARGET.gguf (optional) byte copy of the Q8_0 source whose expert tensors get the exact NVQ reconstruction
                   (re-encoded as Q8_0) for llama-perplexity KLD checks.

Side-file layout (little endian):
  char magic[4] = "NVQ2"; u32 version = 1; u32 n_layer; u32 n_expert;
  n_layer*3 entries (gate, up, down per layer): u32 M (rows), u32 K (inputs), u64 offset, u64 bytes_per_expert
  at offset: n_expert expert blobs, each = 512 B codebooks + M rows
     codebooks: 16 books x [16 int8 coord0][16 int8 coord1]
     row (K/4 + K/64 + 2 bytes): fp16 D | K/64 meta bytes (lo nibble s, hi nibble book) | K/4 code bytes
  weight decode for 64-chunk c of a row, byte j (0..15) of the chunk's 16 code bytes, book b, scale s (meta byte c):
     lo = code & 15 :  w[64c+j]    = D*(s+1)*cb[b].c0[lo],  w[64c+16+j] = D*(s+1)*cb[b].c1[lo]
     hi = code >> 4 :  w[64c+32+j] = D*(s+1)*cb[b].c0[hi],  w[64c+48+j] = D*(s+1)*cb[b].c1[hi]
  => NEON: 4x TBL1 (two 16-byte table regs per book) + 4x SDOT per 64 weights, activations in natural order.
usage: nvq_convert.py OUT.nvq [--fq TARGET.gguf] [--layers 0,1,..]
"""
import sys, json, time, struct, argparse
import numpy as np
import torch
sys.path.insert(0, '/home/admin1/nord-llm/quant')
from vq import Cfg, load_q8, encode_q8, vq_multi, imatrix_weights, rel_err, SRC, IMAT, dev
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--fq'); ap.add_argument('--layers'); ap.add_argument('--log', default=None)
a = ap.parse_args()
from nvq_core import encode, perm_for, CFG, NB, NE

src = {t.name: t for t in GGUFReader(SRC).tensors}
im = {t.name: t for t in GGUFReader(IMAT).tensors}
tgt = {t.name: t for t in GGUFReader(a.fq, 'r+').tensors} if a.fq else None
layers = list(range(40)) if a.layers is None else [int(x) for x in a.layers.split(',')]
log = open(a.log, 'a') if a.log else None


with open(a.out, 'wb') as f:
    hdr = struct.pack('<4sIII', b'NVQ2', 1, 40, 256)
    dir_off = len(hdr); f.write(hdr); f.write(b'\0' * (len(layers) * 3 * 24))
    entries = []
    t0 = time.time(); bits = 0; n = 0
    for L in layers:
        for ty in ('gate', 'up', 'down'):
            name = f'blk.{L}.ffn_{ty}_exps.weight'
            W = load_q8(src[name]); E, R, C = W.shape
            imp, cnt = imatrix_weights(im, name, E, C)
            What, blob = encode(W, imp)
            off = f.tell(); f.write(blob.tobytes())
            entries.append(struct.pack('<IIQQ', R, C, off, blob.shape[1]))
            bits += (blob.shape[1] - 512) * 8 * E; n += E * R * C
            e = rel_err(W, What, imp)
            if tgt is not None:
                tgt[name].data[...] = encode_q8(What)
            rec = dict(layer=L, type=ty, relerr=e, row_bytes=(blob.shape[1] - 512) // R, sec=round(time.time() - t0, 1))
            print(json.dumps(rec), flush=True)
            if log: log.write(json.dumps(rec) + '\n'); log.flush()
            del W, What; torch.cuda.empty_cache()
    f.seek(dir_off); f.write(b''.join(entries))
summ = dict(done=True, expert_bpw_excl_books=bits / n, file_GB=(f.tell() if False else None))
print(json.dumps(summ))
if log: log.write(json.dumps(summ) + '\n')
