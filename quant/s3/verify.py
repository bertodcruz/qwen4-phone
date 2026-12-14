#!/usr/bin/env python3
"""Check the torch model against llama.cpp: same tokens (taken from the llama.cpp logits file), KL(llama || torch),
top-1 agreement and PPL on the scored half of each chunk.
usage: verify.py MODEL.nvq REF_LOGITS.bin [--chunks N]"""
import sys, time, argparse
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import build, LogitsFile, SRC
from gguf import GGUFReader

ap = argparse.ArgumentParser(); ap.add_argument('nvq'); ap.add_argument('ref'); ap.add_argument('--chunks', type=int, default=4)
a = ap.parse_args()
t0 = time.time()
model, cfg = build(a.nvq)
print(f'build {time.time() - t0:.0f}s, GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB', flush=True)
# PLE hash constants vs the gguf
r = GGUFReader(SRC)
kv = lambda n: [int(x) for x in r.fields[n].parts[r.fields[n].data[0]].tolist()] if len(r.fields[n].data) == 1 else [int(r.fields[n].parts[i][0]) for i in r.fields[n].data]
ple = [m for m in model.modules() if type(m).__name__ == 'Qwen4ExpTextNGramEmbedding'][0]
print('PLE multipliers match gguf:', ple.layer_multipliers.cpu().tolist() == kv('qwen4exp.ple.layer_multipliers'),
      '| head sizes match:', ple.ngram_heads_vocab_sizes.cpu().tolist() == kv('qwen4exp.ple.head_vocab_sizes'),
      '| offsets match:', ple.ngram_heads_offsets.cpu().tolist() == kv('qwen4exp.ple.head_offsets'), flush=True)
lf = LogitsFile(a.ref)
kl_sum = agree = nll = n = 0.0
with torch.no_grad():
    for c in range(min(a.chunks, lf.n_chunk)):
        ids = torch.from_numpy(lf.tokens[c].astype(np.int64)).unsqueeze(0).cuda()
        out = model(input_ids=ids, use_cache=False).logits[0].float()             # (n_ctx, vocab)
        lp_t = F.log_softmax(out[lf.first: lf.n_ctx - 1], -1)                       # predicts first+1 .. n_ctx-1
        lp_b = lf.logprobs(c)
        p_b = lp_b.exp()
        kl = (p_b * (lp_b - lp_t)).sum(-1)
        floor = lp_b <= lp_b.min(-1, keepdim=True).values + 1e-6                  # clamped (max-16) entries
        kl_sup = (p_b * (lp_b - lp_t) * (~floor)).sum(-1)
        top = lp_b.topk(32, -1).indices
        dlp = (lp_b.gather(1, top) - lp_t.gather(1, top)).abs().mean()
        print(f'   floor entries/row {float(floor.float().sum(-1).mean()):.0f}  KL above-floor {float(kl_sup.mean()):.5f}  '
              f'mean |dlogp| top32 {float(dlp):.4f}  floor-mass base {float((p_b * floor).sum(-1).mean()):.4f}', flush=True)
        tgt = ids[0, lf.first + 1:]
        kl_sum += float(kl.sum()); agree += float((lp_t.argmax(-1) == lp_b.argmax(-1)).sum())
        nll += float(-lp_t.gather(1, tgt.unsqueeze(1)).sum()); n += kl.numel()
        nll_b = float(-lp_b.gather(1, tgt.unsqueeze(1)).sum())
        print(f'chunk {c}: KL {float(kl.mean()):.5f}  top1 agree {float((lp_t.argmax(-1) == lp_b.argmax(-1)).float().mean()):.4f}  '
              f'PPL torch {np.exp(float(-lp_t.gather(1, tgt.unsqueeze(1)).mean())):.4f}  llama {np.exp(nll_b / kl.numel()):.4f}', flush=True)
print(f'ALL: KL {kl_sum / n:.5f}  top1 agree {agree / n:.4f}  PPL torch {np.exp(nll / n):.4f}  ({time.time() - t0:.0f}s)')
