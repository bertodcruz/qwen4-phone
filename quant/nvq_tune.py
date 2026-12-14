#!/usr/bin/env python3
"""Stage 2 of quality recovery: layer-wise distillation of NVQ2's continuous parameters, codes fixed.

Per layer, gate/up/down are tuned jointly so the routed MoE output on captured calib tokens matches the Q8 teacher:
  loss = || sum_k g_k E_k^q(x) - sum_k g_k E_k(x) ||^2 / ||teacher||^2       (teacher routing and gates)
Trainable per tensor: the 16 codebooks (float, re-quantized to int8 at the end with the scale folded into D),
the fp16 row scales D (log-parametrized) and the per-group 4-bit scales (straight-through rounding, range 1..16).
Codes and codebook ids stay as written by the input file. Writes a new .nvq (same format) and optional fq gguf.
The last 32 captured chunks are validation only (reported before/after, never trained on).

usage: nvq_tune.py IN.nvq OUT.nvq --cap DIR [--student-cap DIR] [--fq TARGET.gguf] [--steps 300] [--layers ..] [--log ..]
"""
import sys, json, time, struct, argparse
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant')
from vq import load_q8, encode_q8, SRC, dev
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--cap', required=True)
ap.add_argument('--student-cap', default=None, help='inputs x from the quantized model (targets still from --cap)')
ap.add_argument('--fq'); ap.add_argument('--layers'); ap.add_argument('--log')
ap.add_argument('--steps', type=int, default=300); ap.add_argument('--bs', type=int, default=8192); ap.add_argument('--lr', type=float, default=2e-3)
a = ap.parse_args()
NB = 16
src = {t.name: t for t in GGUFReader(SRC).tensors}
tgt = {t.name: t for t in GGUFReader(a.fq, 'r+').tensors} if a.fq else None
vin = np.memmap(a.inp, np.uint8, 'r')
assert struct.unpack_from('<4s', vin, 0)[0] == b'NVQ2'
ents = [struct.unpack_from('<IIQQ', vin, 16 + 24 * i) for i in range(120)]
layers = list(range(40)) if a.layers is None else [int(x) for x in a.layers.split(',')]
log = open(a.log, 'a') if a.log else None


def parse(idx, E):
    M, K, off, bpe = ents[idx]
    blob = torch.from_numpy(np.asarray(vin[off: off + bpe * E]).reshape(E, bpe).copy()).to(dev)
    cbq = blob[0, :512].view(torch.int8).view(NB, 2, 16).float().permute(0, 2, 1).contiguous()   # (book, entry, coord)
    nch = K // 64; stride = 2 + nch + K // 4
    rows = blob[:, 512:].reshape(E, M, stride)
    D = rows[:, :, :2].contiguous().view(torch.float16).float()           # (E,M,1)
    meta = rows[:, :, 2:2 + nch].long(); codes = rows[:, :, 2 + nch:].reshape(E, M, nch, 16).long()
    return dict(cbq=cbq, D=D, s=((meta & 15) + 1).float(), book=(meta >> 4).to(torch.uint8), lo=(codes & 15).to(torch.uint8),
                hi=(codes >> 4).to(torch.uint8), M=M, K=K)


class TP(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.books = torch.nn.Parameter(p['cbq'].clone())
        self.logD = torch.nn.Parameter(torch.log(p['D'].clamp_min(1e-12)))
        self.s = torch.nn.Parameter(p['s'].clone())
        self.p = p

    def weights(self, es=None):
        p = self.p
        sel = slice(None) if es is None else es
        bk = self.books[p['book'][sel].long()]                             # (E,M,nch,16,2)
        g = lambda idx, c: torch.gather(bk[..., c], -1, idx.long())
        W = torch.cat([g(p['lo'][sel], 0), g(p['lo'][sel], 1), g(p['hi'][sel], 0), g(p['hi'][sel], 1)], -1)
        s = self.s[sel]
        sq = s + (torch.clamp(torch.round(s), 1, 16) - s).detach()           # STE
        W = W * sq.unsqueeze(-1) * torch.exp(self.logD[sel]).unsqueeze(-1)
        E_, M_ = W.shape[:2]
        return W.reshape(E_, M_, -1)

    def export(self):
        """re-quantize: int8 books (scale folded into D), integer group scales, fp16 D. Returns parsed dict + exact W."""
        with torch.no_grad():
            b = self.books.detach(); sb = float(b.abs().max()) / 127.0
            cbq = torch.round(b / sb).clamp(-127, 127)
            D = (torch.exp(self.logD) * sb).half().float()
            s = torch.clamp(torch.round(self.s), 1, 16)
            q = dict(self.p); q.update(cbq=cbq, D=D, s=s)
            Ws = []
            for e0 in range(0, q['lo'].shape[0], 32):
                sl = slice(e0, e0 + 32)
                bk = cbq[q['book'][sl].long()]; g = lambda idx, c: torch.gather(bk[..., c], -1, idx[sl].long())
                W = torch.cat([g(q['lo'], 0), g(q['lo'], 1), g(q['hi'], 0), g(q['hi'], 1)], -1) * s[sl].unsqueeze(-1) * D[sl].unsqueeze(-1)
                Ws.append(W.reshape(W.shape[0], W.shape[1], -1))
            return q, torch.cat(Ws)


def pack(q, E):
    M, K = q['M'], q['K']; nch = K // 64
    cbytes = (q['lo'].long() | (q['hi'].long() << 4)).to(torch.uint8).reshape(E, M, nch * 16)
    meta = ((q['s'] - 1).to(torch.uint8) | (q['book'] << 4)).reshape(E, M, nch)
    d16 = q['D'].half().view(torch.uint8).reshape(E, M, 2)
    rows = torch.cat([d16, meta, cbytes], -1)
    books = torch.cat([q['cbq'][:, :, 0], q['cbq'][:, :, 1]], -1).to(torch.int8).view(torch.uint8).reshape(1, NB * 32).expand(E, NB * 32)
    return torch.cat([books, rows.reshape(E, -1)], -1).cpu().numpy()


def load_cap(d, L):
    ds = d.split(',')
    x = torch.from_numpy(np.concatenate([np.fromfile(f'{q}/L{L:02d}.x16', np.float16) for q in ds])).view(-1, 2048)
    ids = torch.from_numpy(np.concatenate([np.fromfile(f'{q}/L{L:02d}.ids', np.int32) for q in ds])).view(-1, 8).long()
    w = torch.from_numpy(np.concatenate([np.fromfile(f'{q}/L{L:02d}.w', np.float32) for q in ds])).view(-1, 8)
    return x.to(dev), ids.to(dev), w.to(dev)


def moe(x, ids, w, Wg, Wu, Wd):
    y = torch.zeros(x.shape[0], 2048, device=dev); xf = x.float()
    for e in range(256):
        m = ids == e; t = m.any(1).nonzero().squeeze(1)
        if t.numel() == 0: continue
        g = (w * m).sum(1)[t]; xe = xf[t]
        h = F.silu(xe @ Wg[e].T) * (xe @ Wu[e].T)
        y = y.index_add(0, t, (h @ Wd[e].T) * g.unsqueeze(1))
    return y


from torch.utils.checkpoint import checkpoint


def _expert(xe, g, P, e):
    Wg, Wu, Wd = (P[ty].weights(slice(e, e + 1))[0] for ty in ('gate', 'up', 'down'))
    h = F.silu(xe @ Wg.T) * (xe @ Wu.T)
    return (h @ Wd.T) * g.unsqueeze(1)


def moe_q(x, ids, w, P, grad=True):
    y = torch.zeros(x.shape[0], 2048, device=dev); xf = x.float()
    for e in range(256):
        m = ids == e; t = m.any(1).nonzero().squeeze(1)
        if t.numel() == 0: continue
        g = (w * m).sum(1)[t]; xe = xf[t]
        o = checkpoint(_expert, xe, g, P, e, use_reentrant=False) if grad else _expert(xe, g, P, e)
        y = y.index_add(0, t, o)
    return y


with open(a.out, 'wb') as f:
    hdr = struct.pack('<4sIII', b'NVQ2', 1, 40, 256)
    dir_off = len(hdr); f.write(hdr); f.write(b'\0' * (len(layers) * 3 * 24))
    entries = []; t0 = time.time()
    for L in layers:
        xt, ids, w = load_cap(a.cap, L)
        xs = load_cap(a.student_cap, L)[0] if a.student_cap else xt
        nv = 16384
        Wt = {ty: load_q8(src[f'blk.{L}.ffn_{ty}_exps.weight']) for ty in ('gate', 'up', 'down')}
        with torch.no_grad():                                               # teacher targets
            Y = torch.cat([moe(xt[i:i + 8192], ids[i:i + 8192], w[i:i + 8192], Wt['gate'], Wt['up'], Wt['down'])
                           for i in range(0, xt.shape[0], 8192)]).half()
        del Wt; torch.cuda.empty_cache()
        P = {ty: TP(parse(L * 3 + ti, 256)) for ti, ty in enumerate(('gate', 'up', 'down'))}
        params = [p for m in P.values() for p in m.parameters()]
        opt = torch.optim.Adam([{'params': [m.books for m in P.values()], 'lr': a.lr * 0.5},
                                {'params': [m.logD for m in P.values()], 'lr': a.lr},
                                {'params': [m.s for m in P.values()], 'lr': a.lr * 5}])
        ntr = xt.shape[0] - nv
        g_ = torch.Generator(device=dev).manual_seed(L)

        def val():
            with torch.no_grad():
                yq = torch.cat([moe_q(xs[i:i + 4096], ids[i:i + 4096], w[i:i + 4096], P, grad=False)
                                for i in range(xs.shape[0] - nv, xs.shape[0], 4096)])
                yt = Y[-nv:].float()
                return float(((yq - yt) ** 2).sum() / (yt ** 2).sum())
        v0 = val()
        for step in range(a.steps):
            bi = torch.randint(0, ntr, (a.bs,), device=dev, generator=g_)
            yq = moe_q(xs[bi], ids[bi], w[bi], P)
            yt = Y[bi].float()
            loss = ((yq - yt) ** 2).sum() / (yt ** 2).sum()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            del yq
            if step % 50 == 0: print(json.dumps(dict(layer=L, step=step, loss=float(loss), sec=round(time.time() - t0, 1))), flush=True)
        v1 = val()
        rec = dict(layer=L, val_before=v0, val_after_train=v1)
        for ti, ty in enumerate(('gate', 'up', 'down')):
            q, Wx = P[ty].export()
            blob = pack(q, 256)
            off = f.tell(); f.write(blob.tobytes()); entries.append(struct.pack('<IIQQ', q['M'], q['K'], off, blob.shape[1]))
            if tgt is not None:
                tgt[f'blk.{L}.ffn_{ty}_exps.weight'].data[...] = encode_q8(Wx)
            P[ty].p['_W'] = Wx
        with torch.no_grad():
            yq = torch.cat([moe(xs[i:i + 4096], ids[i:i + 4096], w[i:i + 4096], P['gate'].p['_W'], P['up'].p['_W'], P['down'].p['_W'])
                            for i in range(xs.shape[0] - nv, xs.shape[0], 4096)]); yt = Y[-nv:].float()
            rec['val_after_export'] = float(((yq - yt) ** 2).sum() / (yt ** 2).sum())
        rec['sec'] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
        if log: log.write(json.dumps(rec) + '\n'); log.flush()
        del P, opt, xt, xs, ids, w, Y; torch.cuda.empty_cache()
    f.seek(dir_off); f.write(b''.join(entries))
print(json.dumps(dict(done=True, minutes=(time.time() - t0) / 60)))
