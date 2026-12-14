#!/usr/bin/env python3
# usage: rescore_sim.py BASE_LOGITS.bin VARIANT_LOGITS.bin [K ...]
# Simulates "read the cheap head, rescore its top-K rows at Q8": logits = Q8 logits on the variant's top-K rows,
# variant logits elsewhere. The two files are log-softmax outputs, so the per-row offset between the two heads'
# raw logits is estimated as the median of (base - variant) over the K rescored rows.
# Reports mean KL(base_head || rescored) and top-1 agreement, for the head swap alone (same hidden states).
import sys, numpy as np
def open_logits(p):
    f = open(p, 'rb'); assert f.read(8) == b'_logits_'
    n_ctx, n_vocab, n_chunk = [int(v) for v in np.frombuffer(f.read(12), dtype=np.int32)]
    off = 20 + 4 * n_ctx * n_chunk; nv = 2 * ((n_vocab + 1) // 2) + 4
    rows = (n_ctx - 1 - n_ctx // 2) * n_chunk
    return np.memmap(p, dtype=np.uint16, mode='r', offset=off, shape=(rows, nv)), n_vocab
def logprobs(m, V, drop_floor=False):
    sc = m[:, :4].copy().view(np.float32)            # [scale, min_log_prob]
    raw = m[:, 4:4+V]
    lp = sc[:, 1:2] + raw.astype(np.float32) * sc[:, 0:1]
    if drop_floor:                                    # tokens stored at the max-16 floor: drop and renormalise (the
        lp[raw == 0] = -np.inf                        # floor would otherwise spread ~exp(-16)*V of fake mass)
        mx = lp.max(1, keepdims=True); lp = lp - mx - np.log(np.exp(lp - mx).sum(1, keepdims=True))
    return lp
args = sys.argv[1:]; REF = None
if args[0] == '--ref': REF = open_logits(args[1])[0]; args = args[2:]   # optional: score vs this file (e.g. full-Q8 logits) instead of BASE
A, V = open_logits(args[0]); B, _ = open_logits(args[1])
Ks = [int(k) for k in args[2:]] or [0, 16, 32, 64]
kl = {k: 0.0 for k in Ks}; top1 = {k: 0 for k in Ks}; n = 0
for s in range(0, A.shape[0], 128):
    la = logprobs(A[s:s+128], V, True); lb = logprobs(B[s:s+128], V)
    lr = logprobs(REF[s:s+len(la)], V, True) if REF is not None else la
    pa = np.exp(lr); amax = lr.argmax(1)
    for k in Ks:
        if k == 0:
            lm = lb
        else:
            idx = np.argpartition(-lb, k, axis=1)[:, :k]
            ga = np.take_along_axis(la, idx, 1); ga = np.where(np.isfinite(ga), ga, np.take_along_axis(lb, idx, 1) - 30); gb = np.take_along_axis(lb, idx, 1)
            d = np.median(np.take_along_axis(la, idx[:, :8], 1) - gb[:, :0] if False else (ga - gb), axis=1, keepdims=True)
            lm = lb + d; np.put_along_axis(lm, idx, ga, 1)
        lm = np.where(np.isfinite(lr), lm, -np.inf)   # same support as the (floor-dropped) base row
        mx = lm.max(1, keepdims=True); lm = lm - mx - np.log(np.exp(lm - mx).sum(1, keepdims=True))
        kl[k] += float(np.where(pa > 0, pa * (lr - lm), 0).sum()); top1[k] += int((lm.argmax(1) == amax).sum())
    n += len(la)
print(f'tokens {n}')
for k in Ks:
    print(f'rescore top-{k:<3d}: KL({"REF" if REF is not None else "Q8 head"} || rescored) = {kl[k]/n:.6f}   top-1 agreement {100*top1[k]/n:.3f}%')
