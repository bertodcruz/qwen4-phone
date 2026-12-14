#!/usr/bin/env python3
"""time one 512-token forward by module type (CUDA-synchronised hooks)."""
import sys, time, collections
import numpy as np, torch
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import build, LogitsFile

model, cfg = build('/data/nord/quant/qwen4-experts-nvq2.nvq')
lf = LogitsFile('/data/nord/quant/s3/ref-fqA-genval4.bin')
ids = torch.from_numpy(lf.tokens[0].astype(np.int64)).unsqueeze(0).cuda()
acc = collections.defaultdict(float); start = {}
kinds = ('NVQExperts', 'Qwen4ExpTextGatedDeltaNet', 'Qwen4ExpTextAttention', 'Qwen4ExpTextPLELayer',
         'Qwen4ExpTextGatedResidual', 'Qwen4ExpTextMLP', 'Qwen4ExpTextTopKRouter')
for mod in model.modules():
    k = type(mod).__name__
    if k in kinds:
        def pre(m, i):
            torch.cuda.synchronize(); start[id(m)] = time.time()
        def post(m, i, o, k=k):
            torch.cuda.synchronize(); acc[k] += time.time() - start[id(m)]
        mod.register_forward_pre_hook(pre); mod.register_forward_hook(post)
with torch.no_grad():
    model(input_ids=ids, use_cache=False)                       # warm-up
    acc.clear(); torch.cuda.synchronize(); t0 = time.time()
    model(input_ids=ids, use_cache=False); torch.cuda.synchronize()
tot = time.time() - t0
print(f'forward {tot:.2f}s')
for k, v in sorted(acc.items(), key=lambda x: -x[1]): print(f'  {k:32s} {v:7.2f}s  {100 * v / tot:5.1f}%')
