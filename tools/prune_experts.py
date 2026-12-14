#!/usr/bin/env python3
"""Prune routed experts in a Qwen4 (qwen4exp) GGUF down to K experts per layer.

Scores each expert per layer from an llama-imatrix GGUF (counts + sum of squared
inputs to ffn_down_exps ~ REAP-style "how often x how hard"), keeps the top K,
slices ffn_{gate,up,down}_exps and the router ffn_gate_inp, and writes a new GGUF
with expert_count = K. Everything else is copied untouched.

usage: prune_experts.py IN.gguf IMATRIX.gguf OUT.gguf K [--report scores.json]
"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, '/home/admin1/nord-llm/llama.cpp/gguf-py')
import gguf
from gguf import GGUFReader, GGUFWriter, GGUFValueType

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('imatrix'); ap.add_argument('out'); ap.add_argument('k', type=int)
ap.add_argument('--report')
a = ap.parse_args()

r = GGUFReader(a.inp)
arch = bytes(r.fields['general.architecture'].parts[-1]).decode()
n_exp = int(r.fields[f'{arch}.expert_count'].parts[-1][0])
n_layer = int(r.fields[f'{arch}.block_count'].parts[-1][0])
K = a.k
assert 0 < K <= n_exp

# --- expert scores from imatrix ---
im = GGUFReader(a.imatrix)
imt = {t.name: t for t in im.tensors}
scores = np.zeros((n_layer, n_exp))
for L in range(n_layer):
    base = f'blk.{L}.ffn_down_exps.weight'
    s2 = imt.get(base + '.in_sum2'); cnt = imt.get(base + '.counts')
    if s2 is None or cnt is None:
        raise SystemExit(f'imatrix missing {base}.in_sum2/.counts')
    sum2 = np.asarray(s2.data, dtype=np.float64).reshape(n_exp, -1)   # per expert, per input col
    counts = np.asarray(cnt.data, dtype=np.float64).reshape(n_exp)
    # total squared activation mass routed through the expert = frequency x magnitude
    scores[L] = np.sqrt(sum2.sum(axis=1))
keep = np.argsort(-scores, axis=1)[:, :K]
keep.sort(axis=1)
if a.report:
    json.dump({'K': K, 'keep': keep.tolist(),
               'mass_kept': (np.take_along_axis(scores**2, keep, 1).sum(1) / (scores**2).sum(1)).tolist()},
              open(a.report, 'w'))

# --- write pruned gguf ---
w = GGUFWriter(a.out, arch=arch, use_temp_file=True)
for name, f in r.fields.items():
    if name.startswith('GGUF.') or name == 'general.architecture':
        continue
    vt = f.types[0]
    if name == f'{arch}.expert_count':
        w.add_uint32(name, K); continue
    if name == f'{arch}.expert_used_count':
        w.add_uint32(name, min(int(f.parts[-1][0]), K)); continue
    if vt == GGUFValueType.ARRAY:
        sub = f.types[-1]
        if sub == GGUFValueType.STRING:
            vals = [bytes(f.parts[i]).decode('utf-8', 'replace') for i in f.data]
        else:
            vals = [f.parts[i][0].item() for i in f.data]
        w.add_key_value(name, vals, GGUFValueType.ARRAY, sub_type=sub)
    elif vt == GGUFValueType.STRING:
        w.add_string(name, bytes(f.parts[-1]).decode('utf-8', 'replace'))
    else:
        w.add_key_value(name, f.parts[-1][0].item(), vt)

EXP = ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight')
for t in r.tensors:
    data = t.data
    if t.name.startswith('blk.') and (t.name.endswith(EXP) or t.name.endswith('ffn_gate_inp.weight')):
        L = int(t.name.split('.')[1])
        data = np.ascontiguousarray(data[keep[L]])   # outermost dim is the expert axis
    shape = list(reversed(t.shape.tolist()))
    if t.name.startswith('blk.') and t.name.endswith(EXP + ('ffn_gate_inp.weight',)):
        shape[0] = K
    w.add_tensor(t.name, data, raw_shape=data.shape if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16) and False else None, raw_dtype=t.tensor_type)

w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=True); w.close()
print('wrote', a.out, 'K =', K)
