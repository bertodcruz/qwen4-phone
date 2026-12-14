#!/usr/bin/env python3
"""Fake-quant every routed-expert tensor of a Q8_0 gguf copy IN PLACE with an NVQ config.

usage: fq.py TARGET.gguf --gate CFG --up CFG --down CFG [--hot-frac F --hot-gate CFG ...]
CFG is a python kwargs string for vq.Cfg, e.g. "d=8,k1=8,k2=8".
Optional tiering: per layer, experts sorted by calibration routing count; the top `hot-frac`
get the --hot-* configs (own codebooks), the rest the base configs.
TARGET must be a byte copy of the source Q8_0 gguf (only expert tensors are rewritten).
Reports exact bpw (codes + scales + per-row fp16, codebooks excluded and listed separately).
"""
import sys, json, time, argparse
import numpy as np
import torch
sys.path.insert(0, '/home/admin1/nord-llm/quant')
import vq
from vq import Cfg, load_q8, encode_q8, vq_tensor, imatrix_weights, rel_err, SRC, IMAT
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('target')
ap.add_argument('--gate', required=True); ap.add_argument('--up', required=True); ap.add_argument('--down', required=True)
ap.add_argument('--hot-frac', type=float, default=0.0)
ap.add_argument('--hot-gate'); ap.add_argument('--hot-up'); ap.add_argument('--hot-down')
ap.add_argument('--layers', default=None)
ap.add_argument('--log', required=True)
a = ap.parse_args()

src = {t.name: t for t in GGUFReader(SRC).tensors}
tgt = {t.name: t for t in GGUFReader(a.target, 'r+').tensors}
im = {t.name: t for t in GGUFReader(IMAT).tensors}
layers = range(40) if a.layers is None else [int(x) for x in a.layers.split(',')]
cfgs = {'gate': eval(f'Cfg({a.gate})'), 'up': eval(f'Cfg({a.up})'), 'down': eval(f'Cfg({a.down})')}
hot = {}
if a.hot_frac > 0:
    hot = {'gate': eval(f'Cfg({a.hot_gate})'), 'up': eval(f'Cfg({a.hot_up})'), 'down': eval(f'Cfg({a.hot_down})')}
log = open(a.log, 'a')
log.write(json.dumps(dict(args=vars(a))) + '\n')
bits = 0.0; n = 0; cb_bytes = 0
t0 = time.time()
for L in layers:
    for ty in ('gate', 'up', 'down'):
        name = f'blk.{L}.ffn_{ty}_exps.weight'
        W = load_q8(src[name])
        E, R, C = W.shape
        imp, cnt = imatrix_weights(im, name, E, C)
        What = torch.empty_like(W)
        groups = [(torch.arange(E, device=W.device), cfgs[ty])]
        if hot:
            order = torch.argsort(cnt, descending=True)
            nh = int(round(a.hot_frac * E))
            groups = [(order[:nh], hot[ty]), (order[nh:], cfgs[ty])]
        for idx, cfg in groups:
            if len(idx) == 0:
                continue
            What[idx] = vq_tensor(W[idx].contiguous(), imp[idx].contiguous(), cfg, seed=L)
            bits += cfg.bpw(C) * len(idx) * R * C
            cb_bytes += (2 ** cfg.k1 + (2 ** cfg.k2 if cfg.k2 else 0)) * cfg.d  # int8 codebook entries
        n += E * R * C
        e = rel_err(W, What, imp)
        tgt[name].data[...] = encode_q8(What)
        rec = dict(layer=L, type=ty, relerr=e, sec=round(time.time() - t0, 1))
        log.write(json.dumps(rec) + '\n'); log.flush()
        print(json.dumps(rec), flush=True)
        del W, What
        torch.cuda.empty_cache()
summary = dict(done=True, expert_bpw=bits / n, expert_GB=bits / 8 / 1e9 * (32212254720 / n),
               codebooks_MB_total=cb_bytes / 1e6, minutes=(time.time() - t0) / 60)
log.write(json.dumps(summary) + '\n')
print(json.dumps(summary))
