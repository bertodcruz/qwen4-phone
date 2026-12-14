#!/usr/bin/env python3
"""imatrix-weighted relative error of llama.cpp-quantized expert tensors (same metric as vq.py).
usage: baseline_err.py QUANT.gguf NAME [layers]"""
import sys, json
import numpy as np
import torch
sys.path.insert(0, '/home/admin1/nord-llm/quant')
from vq import load_q8, imatrix_weights, rel_err, SRC, IMAT, dev
from gguf import GGUFReader
from gguf.quants import dequantize

q, nm = sys.argv[1], sys.argv[2]
layers = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '2,20,37').split(',')]
src = {t.name: t for t in GGUFReader(SRC).tensors}
qt = {t.name: t for t in GGUFReader(q).tensors}
im = {t.name: t for t in GGUFReader(IMAT).tensors}
for L in layers:
    for ty in ('gate', 'up', 'down'):
        name = f'blk.{L}.ffn_{ty}_exps.weight'
        W = load_q8(src[name]); E, R, C = W.shape
        imp, _ = imatrix_weights(im, name, E, C)
        t = qt[name]
        Wq = torch.from_numpy(dequantize(np.asarray(t.data), t.tensor_type).reshape(E, R, C).astype(np.float32)).to(dev)
        print(json.dumps(dict(layer=L, type=ty, cfg=nm, qtype=t.tensor_type.name, relerr=rel_err(W, Wq, imp))), flush=True)
