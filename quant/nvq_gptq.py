#!/usr/bin/env python3
"""Stage 1 of quality recovery: re-encode NVQ2 codes with real activation statistics (GPTQ-style error feedback).

Keeps the v1 format bit-for-bit compatible (same codebooks and fp16 row scales D, read from the v1 .nvq file);
re-chooses, per 64-weight group, the codebook id and 4-bit scale, and per pair the 4-bit code, while feeding each
column's quantization error forward through H^-1 (H = sum_t g_t^2 x_t x_t^T over tokens routed to the expert,
from captured teacher activations).  down uses inputs h = silu(gate_q x) * (up_q x) of the already re-encoded
gate/up (sequential, as GPTQ does).

usage: nvq_gptq.py V1.nvq OUT.nvq --cap /data/nord/quant/cap/teacher [--fq TARGET.gguf] [--layers ..] [--log ..]
"""
import sys, json, time, struct, argparse
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant')
from vq import load_q8, encode_q8, imatrix_weights, rel_err, SRC, IMAT, dev
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('v1'); ap.add_argument('out'); ap.add_argument('--cap', required=True)
ap.add_argument('--fq'); ap.add_argument('--layers'); ap.add_argument('--log')
ap.add_argument('--damp', type=float, default=0.01); ap.add_argument('--eb', type=int, default=16)
ap.add_argument('--max-tokens', type=int, default=0)
ap.add_argument('--shrink', type=float, default=0.0, help='H <- (1-a) H + a diag(H): pull toward the diagonal (less calib-specific)')
ap.add_argument('--gen-cap', default=None, help='unrelated-text capture: a layer keeps its re-encode only if MoE error there improves, else v1 bytes')
ap.add_argument('--gen-tokens', type=int, default=24576)
a = ap.parse_args()
NB, NE = 16, 16

src = {t.name: t for t in GGUFReader(SRC).tensors}
im = {t.name: t for t in GGUFReader(IMAT).tensors}
tgt = {t.name: t for t in GGUFReader(a.fq, 'r+').tensors} if a.fq else None
v1 = np.memmap(a.v1, np.uint8, 'r')
magic, ver, nl, ne = struct.unpack_from('<4sIII', v1, 0); assert magic == b'NVQ2'
n_ent = 3 * nl
ents = [struct.unpack_from('<IIQQ', v1, 16 + 24 * i) for i in range(n_ent)]
layers = list(range(40)) if a.layers is None else [int(x) for x in a.layers.split(',')]
log = open(a.log, 'a') if a.log else None


def perm_for(C):
    p = []
    for c in range(C // 64):
        b = 64 * c
        p += sum([[b + j, b + 16 + j] for j in range(16)], []) + sum([[b + 32 + j, b + 48 + j] for j in range(16)], [])
    p = torch.tensor(p, device=dev)
    inv = torch.empty_like(p); inv[p] = torch.arange(C, device=dev)
    return p, inv


def read_v1(idx, E):
    M, K, off, bpe = ents[idx]
    blob = torch.from_numpy(np.asarray(v1[off: off + bpe * E]).reshape(E, bpe).copy()).to(dev)
    books = blob[0, :512].view(torch.int8).view(NB, 2, 16).float()        # [book][coord][entry]
    cbq = books.permute(0, 2, 1).contiguous()                               # (16 books, 16 entries, 2)
    stride = 2 + K // 64 + K // 4
    rows = blob[:, 512:].reshape(E, M, stride)
    D = rows[:, :, :2].contiguous().view(torch.float16).float()            # (E,M,1)
    return cbq, D, M, K


def gptq_encode(Wp, Hp, D, cbq):
    """Wp (Eb,R,C) permuted weights, Hp (Eb,C,C) permuted Hessians (already damped). Returns k, book, codes, Q."""
    Eb, R, C = Wp.shape
    ng = C // 64
    W = Wp.clone()
    # GPTQ: upper Cholesky factor of H^-1
    L = torch.linalg.cholesky(Hp)
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True)                               # (Eb,C,C)
    dH = torch.diagonal(Hp, dim1=-2, dim2=-1).unsqueeze(1)                   # (Eb,1,C) importance for local choices
    k_all = torch.empty(Eb, R, ng, device=dev); b_all = torch.empty(Eb, R, ng, dtype=torch.long, device=dev)
    c_all = torch.empty(Eb, R, ng, 32, dtype=torch.long, device=dev); Q = torch.empty_like(W)
    for g in range(ng):
        c0, c1 = g * 64, (g + 1) * 64
        Wg = W[:, :, c0:c1].view(Eb, R, 32, 2); Ig = dH[:, :, c0:c1].view(Eb, 1, 32, 2)
        # choose book + scale for the group on the current (error-updated) weights: 2 rounds like the v1 converter
        s = torch.sqrt((Ig * Wg * Wg).sum((-1, -2)) / Ig.sum((-1, -2)).clamp_min(1e-30))     # (Eb,R)
        # v1 books are in "unit" space where w = D*(k+1)*cbq; initial k from rms relative to codebook rms
        cb_rms = cbq.pow(2).mean().sqrt()
        k = torch.clamp(torch.round(s / (D.squeeze(-1) * cb_rms) - 1), 0, 15)
        for it in range(2):
            gs = (D.squeeze(-1) * (k + 1)).view(Eb, R, 1, 1, 1)
            best = None
            for b in range(NB):
                cand = cbq[b].view(1, 1, 1, NE, 2) * gs
                err = (Ig.unsqueeze(-2) * (Wg.unsqueeze(-2) - cand) ** 2).sum(-1)
                e_min, idx = err.min(-1); ge = e_min.sum(-1)
                if best is None:
                    best, bi, bb = ge, idx, torch.zeros_like(ge, dtype=torch.long)
                else:
                    m = ge < best; best = torch.where(m, ge, best); bi = torch.where(m.unsqueeze(-1), idx, bi); bb[m] = b
            Qc = cbq[bb.unsqueeze(-1), bi]                                     # (Eb,R,32,2)
            if it == 0:
                num = (Ig * Wg * Qc).sum((-1, -2)); den = (Ig * Qc * Qc).sum((-1, -2)).clamp_min(1e-30)
                k = torch.clamp(torch.round(num / den / D.squeeze(-1) - 1), 0, 15)
        k_all[:, :, g] = k; b_all[:, :, g] = bb
        books = cbq[bb]                                                        # (Eb,R,16,2) per-row chosen book
        scale = (D.squeeze(-1) * (k + 1)).unsqueeze(-1).unsqueeze(-1)         # (Eb,R,1,1)
        cand_all = books * scale                                               # (Eb,R,16,2) candidate pairs
        Err = torch.zeros(Eb, R, 64, device=dev)
        for p in range(32):
            j = c0 + 2 * p
            w2 = W[:, :, j:j + 2]                                              # (Eb,R,2)
            d = ((w2.unsqueeze(2) - cand_all) ** 2 * dH[:, :, j:j + 2].unsqueeze(2)).sum(-1)   # (Eb,R,16)
            ci = d.argmin(-1); c_all[:, :, g, p] = ci
            q2 = torch.gather(cand_all, 2, ci.view(Eb, R, 1, 1).expand(Eb, R, 1, 2)).squeeze(2)
            Q[:, :, j:j + 2] = q2
            for t in range(2):                                                 # column-wise GPTQ feedback
                col = j + t
                e = (W[:, :, col] - Q[:, :, col]) / U[:, col, col].unsqueeze(1)   # (Eb,R)
                Err[:, :, col - c0] = e
                if col + 1 < c1:
                    W[:, :, col + 1:c1] -= e.unsqueeze(-1) * U[:, col, col + 1:c1].unsqueeze(1)
        if c1 < C:                                                             # lazy batch update of the rest
            W[:, :, c1:] -= torch.bmm(Err, U[:, c0:c1, c1:])
    return k_all, b_all, c_all, Q


def decode_v1(idx, E):
    return torch.cat([decode_v1_(idx, e0, min(E, e0 + 32)).half().cpu() for e0 in range(0, E, 32)], 0)


def decode_v1_(idx, e0, e1):
    M, K, off, bpe = ents[idx]
    E = e1 - e0
    blob = torch.from_numpy(np.asarray(v1[off + bpe * e0: off + bpe * e1]).reshape(E, bpe).copy()).to(dev)
    cbq = blob[0, :512].view(torch.int8).view(NB, 2, 16).float().permute(0, 2, 1)   # (book, entry, coord)
    nch = K // 64; stride = 2 + nch + K // 4
    rows = blob[:, 512:].reshape(E, M, stride)
    D = rows[:, :, :2].contiguous().view(torch.float16).float()
    meta = rows[:, :, 2:2 + nch].long(); codes = rows[:, :, 2 + nch:].reshape(E, M, nch, 16).long()
    s_ = (meta & 15).float() + 1; b = meta >> 4
    lo, hi = codes & 15, codes >> 4
    bk = cbq[b]                                                     # (E,M,nch,16,2)
    g0 = lambda idx_, c: torch.gather(bk[..., c], 3, idx_)
    Wd = torch.cat([g0(lo, 0), g0(lo, 1), g0(hi, 0), g0(hi, 1)], -1)  # (E,M,nch,64) natural order
    return (Wd * s_.unsqueeze(-1) * D.unsqueeze(-1)).view(E, M, K)


def moe_out(VAL, Wd):
    x, ids, w = VAL
    y = torch.zeros(x.shape[0], 2048, device=dev); xf = x.float()
    Wd = {k: v for k, v in Wd.items()}
    for e in range(256):
        m = ids == e; t = m.any(1).nonzero().squeeze(1)
        if t.numel() == 0: continue
        g = (w * m).sum(1)[t]; xe = xf[t]
        h = F.silu(xe @ Wd['gate'][e].to(dev).float().T) * (xe @ Wd['up'][e].to(dev).float().T)
        y.index_add_(0, t, (h @ Wd['down'][e].to(dev).float().T) * g.unsqueeze(1))
    return y


def pack(cbq, D, k, bk, codes, E, R, C):
    ng = C // 64
    cbytes = (codes[..., :16] | (codes[..., 16:] << 4)).to(torch.uint8).view(E, R, ng * 16)
    meta = (k.to(torch.uint8) | (bk.to(torch.uint8) << 4)).view(E, R, ng)
    d16 = D.half().view(torch.uint8).view(E, R, 2)
    rows = torch.cat([d16, meta, cbytes], -1)
    books = torch.cat([cbq[..., 0], cbq[..., 1]], -1).to(torch.int8).view(torch.uint8).reshape(1, NB * 32).expand(E, NB * 32)
    return torch.cat([books, rows.reshape(E, -1)], -1).cpu().numpy()


def load_cap(L):
    ds = a.cap.split(',')                          # several capture dirs, joined in order (validation = tail of the last)
    x = torch.from_numpy(np.concatenate([np.fromfile(f'{d}/L{L:02d}.x16', np.float16) for d in ds])).view(-1, 2048)
    ids = torch.from_numpy(np.concatenate([np.fromfile(f'{d}/L{L:02d}.ids', np.int32) for d in ds])).view(-1, 8)
    w = torch.from_numpy(np.concatenate([np.fromfile(f'{d}/L{L:02d}.w', np.float32) for d in ds])).view(-1, 8)
    nv = 16384                                     # last 32 chunks: validation only, never used for H
    xv, iv, wv = x[-nv:], ids[-nv:], w[-nv:]
    x, ids, w = x[:-nv], ids[:-nv], w[:-nv]
    if a.max_tokens:
        x, ids, w = x[:a.max_tokens], ids[:a.max_tokens], w[:a.max_tokens]
    return x.to(dev), ids.to(dev).long(), w.to(dev), (xv.to(dev), iv.to(dev).long(), wv.to(dev))


def load_gen(L):
    x = torch.from_numpy(np.fromfile(f'{a.gen_cap}/L{L:02d}.x16', np.float16)).view(-1, 2048)[:a.gen_tokens]
    ids = torch.from_numpy(np.fromfile(f'{a.gen_cap}/L{L:02d}.ids', np.int32)).view(-1, 8)[:a.gen_tokens]
    w = torch.from_numpy(np.fromfile(f'{a.gen_cap}/L{L:02d}.w', np.float32)).view(-1, 8)[:a.gen_tokens]
    return x.to(dev), ids.to(dev).long(), w.to(dev)


def hessians(X, ids, w, es, im_diag, C):
    """H_e = sum g^2 x x^T for experts es; X (T,C) on GPU. Damped; experts with few tokens blended with imatrix diag."""
    Hs = []; ns = []
    for e in es:
        m = (ids == e)
        t = m.any(1).nonzero().squeeze(1)
        g = (w * m).sum(1)[t]
        Xe = X[t].float() * g.unsqueeze(1)
        H = Xe.T @ Xe
        if a.shrink > 0: H = (1 - a.shrink) * H + a.shrink * torch.diag(torch.diagonal(H))
        n = int(t.numel())
        diag_im = im_diag[e]                                                   # E[x^2] from imatrix (per routed token)
        if n < 4 * C:                                                          # too few samples for a full-rank H: shrink to diag
            lam = 1.0 - n / (4 * C)
            H = (1 - lam) * H + lam * torch.diag(diag_im * max(n, 1) * float((g ** 2).mean() if n else 1.0))
        H += a.damp * torch.diag(torch.diagonal(H)).mean() * torch.eye(C, device=dev) + 1e-8 * torch.eye(C, device=dev)
        Hs.append(H); ns.append(n)
    return torch.stack(Hs), ns


with open(a.out, 'wb') as f:
    hdr = struct.pack('<4sIII', b'NVQ2', 1, 40, 256)
    dir_off = len(hdr); f.write(hdr); f.write(b'\0' * (len(layers) * 3 * 24))
    entries = []; t0 = time.time()
    for L in layers:
        X, ids, wts, VAL = load_cap(L)
        Wq = {}; Wt = {}; Wv1 = {}; blobs = {}; shapes = {}
        for ti, ty in enumerate(('gate', 'up', 'down')):
            name = f'blk.{L}.ffn_{ty}_exps.weight'
            W = load_q8(src[name]); E, R, C = W.shape
            imp, cnt = imatrix_weights(im, name, E, C)
            im_diag = imp / cnt.clamp_min(1).unsqueeze(1)
            cbq, D, M, K = read_v1(L * 3 + ti, E)
            assert (M, K) == (R, C)
            p, inv = perm_for(C)
            kA = torch.empty(E, R, C // 64, device=dev); bA = torch.empty(E, R, C // 64, dtype=torch.long, device=dev)
            cA = torch.empty(E, R, C // 64, 32, dtype=torch.long, device=dev); What = torch.empty_like(W)
            for e0 in range(0, E, a.eb):
                es = list(range(e0, min(E, e0 + a.eb)))
                if ty == 'down':   # inputs to down: h from the re-encoded gate/up
                    Hl = []
                    for e in es:
                        m = (ids == e); t = m.any(1).nonzero().squeeze(1); g = (wts * m).sum(1)[t]
                        xe = X[t].float()
                        h = F.silu(xe @ Wq['gate'][e].to(dev).float().T) * (xe @ Wq['up'][e].to(dev).float().T)
                        He = (h * g.unsqueeze(1)).T @ (h * g.unsqueeze(1)); n = int(t.numel())
                        if a.shrink > 0: He = (1 - a.shrink) * He + a.shrink * torch.diag(torch.diagonal(He))
                        if n < 4 * C:
                            lam = 1.0 - n / (4 * C)
                            He = (1 - lam) * He + lam * torch.diag(im_diag[e] * max(n, 1) * float((g ** 2).mean() if n else 1.0))
                        He += a.damp * torch.diag(torch.diagonal(He)).mean() * torch.eye(C, device=dev) + 1e-8 * torch.eye(C, device=dev)
                        Hl.append(He)
                    H = torch.stack(Hl)
                else:
                    H, _ = hessians(X, ids, wts, es, im_diag, C)
                Hp = H[:, p][:, :, p]
                k, bk, codes, Qp = gptq_encode(W[es][..., p].contiguous(), Hp, D[es], cbq)
                kA[es] = k; bA[es] = bk; cA[es] = codes; What[es] = Qp[..., inv]
                del H, Hp
            blobs[ty] = pack(cbq, D, kA, bA, cA, E, R, C); shapes[ty] = (R, C)
            e_im = rel_err(W, What, imp)
            rec = dict(layer=L, type=ty, relerr_imatrix=e_im, sec=round(time.time() - t0, 1))
            print(json.dumps(rec), flush=True)
            if log: log.write(json.dumps(rec) + '\n'); log.flush()
            Wq[ty] = What.half().cpu(); Wt[ty] = W.half().cpu()
            del W, What; torch.cuda.empty_cache()
            Wv1[ty] = decode_v1(L * 3 + ti, E)
        yt = moe_out(VAL, Wt); e_new = float(((moe_out(VAL, Wq) - yt) ** 2).sum() / (yt ** 2).sum())
        e_old = float(((moe_out(VAL, Wv1) - yt) ** 2).sum() / (yt ** 2).sum())
        rec = dict(layer=L, val_moe_relerr_v1=e_old, val_moe_relerr_new=e_new)
        keep = True
        if a.gen_cap:
            GEN = load_gen(L); gt = moe_out(GEN, Wt)
            g_new = float(((moe_out(GEN, Wq) - gt) ** 2).sum() / (gt ** 2).sum())
            g_old = float(((moe_out(GEN, Wv1) - gt) ** 2).sum() / (gt ** 2).sum())
            keep = g_new < g_old
            rec.update(gen_moe_relerr_v1=g_old, gen_moe_relerr_new=g_new, kept=keep)
            del GEN, gt
        for ti, ty in enumerate(('gate', 'up', 'down')):
            R, C = shapes[ty]
            if keep:
                blob = blobs[ty]; bpe = blob.shape[1]; data = blob.tobytes(); Wsrc = Wq[ty]
            else:                                                              # keep the v1 bytes for this layer
                _, _, voff, bpe = ents[L * 3 + ti]; data = np.asarray(v1[voff: voff + bpe * 256]).tobytes(); Wsrc = Wv1[ty]
            off = f.tell(); f.write(data); entries.append(struct.pack('<IIQQ', R, C, off, bpe))
            if tgt is not None:
                tgt[f'blk.{L}.ffn_{ty}_exps.weight'].data[...] = encode_q8(Wsrc.to(dev).float())
        print(json.dumps(rec), flush=True)
        if log: log.write(json.dumps(rec) + '\n'); log.flush()
        del X, ids, wts, Wq, Wt, Wv1, blobs; torch.cuda.empty_cache()
    f.seek(dir_off); f.write(b''.join(entries))
print(json.dumps(dict(done=True, minutes=(time.time() - t0) / 60)))
