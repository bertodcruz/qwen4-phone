#!/usr/bin/env python3
"""Write an NVQ2 expert file's exact reconstruction (as Q8_0) into a byte copy of a Q8_0 gguf, for llama-perplexity.
usage: nvq_to_fq.py IN.nvq TARGET.gguf      (TARGET: e.g. cp fq-A.gguf TARGET first; only expert tensors change)"""
import sys, struct
import numpy as np, torch
sys.path.insert(0, '/home/admin1/nord-llm/quant'); sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from vq import encode_q8
from nvq_model import NVQTensor, read_nvq_experts
from gguf import GGUFReader

v, ents, nl, ne = read_nvq_experts(sys.argv[1])
tgt = {t.name: t for t in GGUFReader(sys.argv[2], 'r+').tensors}
for L in range(nl):
    for ti, ty in enumerate(('gate', 'up', 'down')):
        M, K, off, bpe = ents[L * 3 + ti]
        t = NVQTensor(np.asarray(v[off: off + bpe * ne]), ne, M, K).cuda()
        with torch.no_grad():
            W = torch.cat([t.weight(slice(e, e + 32), torch.float32) for e in range(0, ne, 32)])
        tgt[f'blk.{L}.ffn_{ty}_exps.weight'].data[...] = encode_q8(W)
        del t, W; torch.cuda.empty_cache()
    print('layer', L, flush=True)
print('done')
