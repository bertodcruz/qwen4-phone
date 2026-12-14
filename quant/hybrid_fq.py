#!/usr/bin/env python3
"""Make a hybrid fake-quant gguf: copy expert tensors of the given layers from FROM.gguf into TARGET.gguf (in place).
TARGET must already be a byte copy of a gguf with identical tensor layout (e.g. cp fq-A.gguf hyb.gguf).
usage: hybrid_fq.py TARGET.gguf FROM.gguf --layers 0-19"""
import sys, argparse
sys.path.insert(0, '/home/admin1/nord-llm/quant')
from gguf import GGUFReader

ap = argparse.ArgumentParser(); ap.add_argument('target'); ap.add_argument('src'); ap.add_argument('--layers', required=True)
a = ap.parse_args()
lo, hi = (int(v) for v in a.layers.split('-'))
tgt = {t.name: t for t in GGUFReader(a.target, 'r+').tensors}
src = {t.name: t for t in GGUFReader(a.src).tensors}
n = 0
for L in range(lo, hi + 1):
    for ty in ('gate', 'up', 'down'):
        name = f'blk.{L}.ffn_{ty}_exps.weight'
        assert tgt[name].data.shape == src[name].data.shape
        tgt[name].data[...] = src[name].data; n += 1
print(f'copied {n} expert tensors (layers {lo}-{hi}) from {a.src}')
