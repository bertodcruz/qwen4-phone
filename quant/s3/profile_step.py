#!/usr/bin/env python3
"""time the parts of one training step; torch.profiler table of the backward's top CUDA/CPU ops."""
import sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import build, LogitsFile, NVQExperts

model, cfg = build('/data/nord/quant/qwen4-experts-nvq2.nvq')
for p in model.parameters(): p.requires_grad_(False)
nvq = [m for m in model.modules() if isinstance(m, NVQExperts)]
ps = [p for m in nvq for t in (m.gate, m.up, m.down) for p in (t.books, t.logD, t.s)]
for p in ps: p.requires_grad_(True)
opt = torch.optim.Adam(ps, lr=1e-4)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.train()
lf = LogitsFile('/data/nord/quant/s3/kd-gencal.bin')
ids = torch.from_numpy(lf.tokens[0].astype(np.int64)).unsqueeze(0).cuda()
sync = torch.cuda.synchronize
def step(prof=None):
    sync(); t0 = time.time()
    lp_b = lf.logprobs(0); sync(); t1 = time.time()
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=256).logits[0, :-1].float()
    loss = (lp_b.exp() * (lp_b - F.log_softmax(logits, -1))).sum(-1).mean(); sync(); t2 = time.time()
    loss.backward(); sync(); t3 = time.time()
    opt.step(); opt.zero_grad(set_to_none=True); sync(); t4 = time.time()
    print(f'read {t1 - t0:.2f}s  fwd {t2 - t1:.2f}s  bwd {t3 - t2:.2f}s  opt {t4 - t3:.2f}s', flush=True)
step(); step()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
    step()
print(prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=15))
print(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=12))
