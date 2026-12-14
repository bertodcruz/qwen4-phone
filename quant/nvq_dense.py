#!/usr/bin/env python3
"""NVQ2 for dense tensors (same encoder, row layout and kernel as the routed experts; each tensor = one "expert").

Side-file layout (little endian), version 2 = dense:
  char magic[4] = "NVQ2"; u32 version = 2; u32 n_tensor; u32 reserved = 1;
  n_tensor entries: char name[64] (gguf tensor name, NUL padded); u32 M (rows); u32 K (inputs); u64 offset; u64 bytes
  at offset: one blob = 512 B codebooks (16 books x [16 int8 c0][16 int8 c1]) + M rows of
             [fp16 D | K/64 meta (lo nibble s, hi nibble book) | K/4 code bytes]   -- identical to an expert blob
  bpw = 2 + 8/64 + 16/K (+ 4096/(M*K) for the books)

usage: nvq_dense.py OUT.nvq --match attn_qkv_gate [--fq TARGET.gguf] [--log ..]
  --fq: a byte copy of a Q8_0 gguf (e.g. fq-A.gguf); matched tensors get the exact NVQ2 reconstruction as Q8_0.
"""
import sys, json, time, struct, argparse
import numpy as np
import torch
sys.path.insert(0, '/home/admin1/nord-llm/quant')
from vq import load_q8, encode_q8, rel_err, SRC, IMAT, dev
from nvq_core import encode
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--match', required=True); ap.add_argument('--fq'); ap.add_argument('--log')
a = ap.parse_args()
src = [t for t in GGUFReader(SRC).tensors if a.match in t.name and t.name.endswith('.weight')]
im = {t.name: t for t in GGUFReader(IMAT).tensors}
tgt = {t.name: t for t in GGUFReader(a.fq, 'r+').tensors} if a.fq else None
log = open(a.log, 'a') if a.log else None
assert all(t.tensor_type.name == 'Q8_0' for t in src), 'source tensors must be Q8_0'


class T1:  # view a 2-D Q8_0 tensor as (1, R, bytes) for load_q8
    def __init__(self, t): self.data = np.asarray(t.data)[None]


with open(a.out, 'wb') as f:
    f.write(struct.pack('<4sIII', b'NVQ2', 2, len(src), 1))
    dir_off = f.tell(); f.write(b'\0' * (len(src) * 88))
    entries = []; t0 = time.time(); bits = n = 0
    for t in src:
        W = load_q8(T1(t)); _, R, C = W.shape
        s2 = torch.from_numpy(np.asarray(im[t.name + '.in_sum2'].data, dtype=np.float32).reshape(1, C).copy()).to(dev)
        imp = s2 + 0.01 * s2.mean()
        What, blob = encode(W, imp)
        off = f.tell(); f.write(blob.tobytes())
        entries.append(struct.pack('<64sIIQQ', t.name.encode(), R, C, off, blob.shape[1]))
        bits += blob.shape[1] * 8; n += R * C
        e = rel_err(W, What, imp)
        if tgt is not None:
            tgt[t.name].data[...] = encode_q8(What)[0]
        rec = dict(tensor=t.name, M=R, K=C, relerr=e, bytes=int(blob.shape[1]), sec=round(time.time() - t0, 1))
        print(json.dumps(rec), flush=True)
        if log: log.write(json.dumps(rec) + '\n'); log.flush()
        del W, What; torch.cuda.empty_cache()
    f.seek(dir_off); f.write(b''.join(entries))
summ = dict(done=True, n_tensor=len(src), bpw_incl_books=bits / n, MB=bits / 8e6)
print(json.dumps(summ))
if log: log.write(json.dumps(summ) + '\n')
