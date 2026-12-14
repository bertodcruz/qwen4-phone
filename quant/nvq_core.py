"""NVQ2 encoder shared by nvq_convert.py (experts) and nvq_dense.py (dense tensors). Layout: see nvq_convert.py."""
import torch
from vq import Cfg, vq_multi, dev
CFG = Cfg(d=2, k1=4, G=64, nc=16)
NB, NE = 16, 16


def perm_for(C):
    p = []
    for c in range(C // 64):
        b = 64 * c
        p += sum([[b + j, b + 16 + j] for j in range(16)], []) + sum([[b + 32 + j, b + 48 + j] for j in range(16)], [])
    p = torch.tensor(p, device=dev)
    inv = torch.empty_like(p); inv[p] = torch.arange(C, device=dev)
    return p, inv


def encode(W, imp):
    E, R, C = W.shape
    ng = C // 64
    p, inv = perm_for(C)
    Wp = W[..., p].contiguous(); Ip = imp[..., p].contiguous()
    cbs, sel, s_opt = vq_multi(Wp, Ip, CFG, ret_state=True)
    cb = torch.stack(cbs, 0)                                    # (16 books, 16 entries, 2)
    cbscale = float(cb.abs().max()) / 127.0
    cbq = torch.round(cb / cbscale).clamp(-127, 127)            # int8 values
    smax = s_opt.amax(-1, keepdim=True).clamp_min(1e-12)        # (E,R,1)
    D = (smax * cbscale / 16).half().float()                    # fp16 row scale actually stored
    unit = D / cbscale * 16                                     # == smax up to fp16 rounding
    k = torch.clamp(torch.round(s_opt / unit * 16 - 1), 0, 15)  # (E,R,ng)
    Q = torch.empty(E, R, ng, 32, 2, device=dev); bidx = torch.empty(E, R, ng, 32, dtype=torch.long, device=dev)
    bbook = torch.empty(E, R, ng, dtype=torch.long, device=dev)
    for e0 in range(0, E, 16):                                   # chunk experts (the 16-book search is memory hungry)
        sl = slice(e0, e0 + 16); Eb = min(16, E - e0)
        Wg = Wp[sl].view(Eb, R, ng, 32, 2); Ig = Ip[sl].view(Eb, 1, ng, 32, 2); Dc = D[sl]; kc = k[sl]
        for it in range(2):
            gs = (Dc * (kc + 1)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)   # (Eb,R,ng,1,1,1)
            best = None
            for b in range(NB):                                  # pick book + codes per group
                cand = cbq[b].view(1, 1, 1, 1, NE, 2) * gs
                err = (Ig.unsqueeze(-2) * (Wg.unsqueeze(-2) - cand) ** 2).sum(-1)  # (Eb,R,ng,32,16)
                e_min, idx = err.min(-1)
                ge = e_min.sum(-1)
                if best is None:
                    best, bi, bb = ge, idx, torch.zeros_like(ge, dtype=torch.long)
                else:
                    m = ge < best
                    best = torch.where(m, ge, best); bi = torch.where(m.unsqueeze(-1), idx, bi); bb[m] = b
                del cand, err
            Qc = cbq[bb.unsqueeze(-1), bi]
            if it == 0:                                          # LS refit of the 4-bit group scale for the chosen codes
                num = (Ig * Wg * Qc).sum((-1, -2)); den = (Ig * Qc * Qc).sum((-1, -2)).clamp_min(1e-30)
                kc = torch.clamp(torch.round(num / den / Dc - 1), 0, 15)
        Q[sl] = Qc; bidx[sl] = bi; bbook[sl] = bb; k[sl] = kc
    What_p = (Q * (D * (k + 1)).unsqueeze(-1).unsqueeze(-1)).view(E, R, C)
    What = What_p[..., inv]
    # ---- pack bytes
    codes = bidx.to(torch.uint8).view(E, R, ng, 32)              # pair p of chunk
    cbytes = (codes[..., :16] | (codes[..., 16:] << 4)).view(E, R, ng * 16)
    meta = (k.to(torch.uint8) | (bbook.to(torch.uint8) << 4)).view(E, R, ng)
    d16 = D.half().view(torch.uint8).view(E, R, 2)
    rows = torch.cat([d16, meta, cbytes], -1)                    # (E,R,2+ng+16ng)
    books = torch.cat([cbq[..., 0], cbq[..., 1]], -1).to(torch.int8).view(torch.uint8).view(1, NB * 32).expand(E, NB * 32)
    blob = torch.cat([books, rows.reshape(E, -1)], -1)           # (E, 512 + R*rowbytes)
    return What, blob.cpu().numpy()
