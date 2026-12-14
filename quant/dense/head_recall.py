#!/usr/bin/env python3
# usage: head_recall.py BASE_LOGITS.bin VARIANT_LOGITS.bin
# Both files are llama-perplexity --kl-divergence-base outputs over the same tokens, differing only in output.weight.
# Reports: P(base argmax in variant top-K), P(base top-20 set fully inside variant top-K), variant top-1 agreement.
import sys, numpy as np
def open_logits(p):
    f = open(p, 'rb'); assert f.read(8) == b'_logits_'
    n_ctx, n_vocab, n_chunk = [int(v) for v in np.frombuffer(f.read(12), dtype=np.int32)]
    off = 20 + 4 * n_ctx * n_chunk
    nv = 2 * ((n_vocab + 1) // 2) + 4
    rows = (n_ctx - 1 - n_ctx // 2) * n_chunk
    return np.memmap(p, dtype=np.uint16, mode='r', offset=off, shape=(rows, nv)), n_vocab
A, V = open_logits(sys.argv[1]); B, V2 = open_logits(sys.argv[2])
assert V == V2 and A.shape == B.shape, (A.shape, B.shape)
Ks = [1, 4, 8, 16, 32, 64, 128]
hit = {k: 0 for k in Ks}; set20 = {k: 0 for k in Ks}; n = 0
for s in range(0, A.shape[0], 256):
    a = A[s:s+256, 4:4+V].astype(np.int32); b = B[s:s+256, 4:4+V].astype(np.int32)
    amax = a.max(1, keepdims=True)
    top_a = (a == amax)                                   # base argmax (ties all count as the argmax set)
    a20 = np.argpartition(-a, 20, axis=1)[:, :20]
    order_b = np.argpartition(-b, 128, axis=1)[:, :128]
    ob = np.take_along_axis(b, order_b, 1); order_b = np.take_along_axis(order_b, np.argsort(-ob, 1), 1)
    for k in Ks:
        tk = order_b[:, :k]
        hit[k] += int(np.take_along_axis(top_a, tk, 1).any(1).sum())
        set20[k] += int(sum(np.isin(a20[i], tk[i]).all() for i in range(len(a)))) if k >= 20 else 0
    n += len(a)
print(f'tokens {n}')
for k in Ks:
    print(f'top-{k:<4d} contains base argmax: {100*hit[k]/n:8.4f}%  ({n-hit[k]} misses)' + (f'   contains full base top-20: {100*set20[k]/n:7.3f}%' if k >= 20 else ''))
