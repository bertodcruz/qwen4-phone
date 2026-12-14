import os
"""Frozen deployed MTP head (phone files) as a loss on the student trunk's h_nextn.

Head = dense from nord-mtp2-q8d.gguf + routed experts from mtp2-exp-q2r.gguf (nord-only Q2R, decoded here exactly as
engine/nord/kernels.c mm_qr_generic) + the trunk's token_embd and the draft-vocab rows of its output matrix
(nord-draft-vocab.bin), i.e. what the phone runs. Uses the engine agent's torch port /data/nord/mtp-tune/scripts/mtp.py.

loss = sum_d w_d * CE(draft_d over the draft vocab, generated token), w_d = decay^(d-1)   (chained, training-time test)
Sequences: tokens of the MTP shards (/data/nord/mtp-tune/shards/*/meta.json), generated part only.
"""
import glob, json, random, struct, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/data/nord/mtp-tune/scripts')
import mtp as MT  # noqa: E402

DENSE = '/data/nord/nord-mtp2-q8d.gguf'
EXPS = '/data/nord/mtp2-exp-q2r.gguf'
VOCAB = '/data/nord/nord-draft-vocab.bin'
SHARDS = '/data/nord/mtp-tune/shards'
GT_Q2R = 200


# ---------------------------------------------------------------- minimal gguf reader (gguf-py rejects type 200)
def _gguf_tensors(path):
    f = open(path, 'rb'); b = f.read(); f.close()
    o = 0
    def rd(fmt):
        nonlocal o; v = struct.unpack_from(fmt, b, o); o += struct.calcsize(fmt); return v[0]
    def rs():
        nonlocal o; n = rd('<Q'); s = b[o:o + n].decode(); o += n; return s
    SZ = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    def rv(t):
        if t == 8: return rs()
        if t == 9:
            et = rd('<I'); n = rd('<Q'); return [rv(et) for _ in range(n)]
        return rd('<' + SZ[t])
    assert b[:4] == b'GGUF'; o = 4
    rd('<I'); nt = rd('<Q'); nkv = rd('<Q')
    kv = {}
    for _ in range(nkv):
        k = rs(); kv[k] = rv(rd('<I'))
    ts = []
    for _ in range(nt):
        name = rs(); nd = rd('<I'); ne = [rd('<Q') for _ in range(nd)]; ty = rd('<I'); off = rd('<Q')
        ts.append((name, ne, ty, off))
    al = kv.get('general.alignment', 32); base = (o + al - 1) // al * al
    return b, base, ts


def q2r_dequant(buf: np.ndarray, M: int, K: int) -> np.ndarray:
    """one Q2R matrix (M rows, K cols, 4-row groups x 64-blocks of [4x16 code bytes | d0 m0 .. d3 m3 fp16]) -> f32 (M, K)."""
    nb = K // 64
    blk = buf.reshape(M // 4, nb, 80)
    codes = blk[..., :64].reshape(M // 4, nb, 4, 16)                          # (g, b, r, j)
    dm = blk[..., 64:].copy().view(np.float16).astype(np.float32).reshape(M // 4, nb, 4, 2)
    L = np.stack([(codes >> (2 * k)) & 3 for k in range(4)], 3).astype(np.float32)   # (g, b, r, k, j): weight 16k+j
    W = L * dm[..., 0][..., None, None] + dm[..., 1][..., None, None]
    return W.reshape(M // 4, nb, 4, 64).transpose(0, 2, 1, 3).reshape(M, K)


def load_q2r_experts(path=EXPS):
    b, base, ts = _gguf_tensors(path)
    out = {}
    for name, ne, ty, off in ts:
        assert ty == GT_Q2R, (name, ty)
        K, M, E = ne                                                           # ggml ne0 = cols
        per = M * K // 64 * 20
        raw = np.frombuffer(b, np.uint8, E * per, base + off)
        out[name] = torch.from_numpy(np.stack([q2r_dequant(raw[e * per:(e + 1) * per], M, K) for e in range(E)]))
    return out


class FrozenMTP(torch.nn.Module):
    def __init__(self, tok_embd: torch.Tensor, output: torch.Tensor, device='cuda', decay=0.7, K=7):
        super().__init__()
        W, _ = MT.load_gguf(DENSE)                                             # dense head at Q8 (dequantized)
        W.update(load_q2r_experts())                                           # phone experts replace the Q4_0 ones
        W['token_embd.weight'] = torch.empty(0); W['output.weight'] = torch.empty(0)
        W = {k: (v.to(torch.bfloat16) if v.dim() >= 2 else v) for k, v in W.items()}
        m = MT.MTP(W)
        for p in m.parameters(): p.requires_grad_(False)
        ids = torch.from_numpy(np.fromfile(VOCAB, np.int32).astype(np.int64))
        ids = ids[:ids.numel() & ~3]                                           # engine: n &= ~3
        m.tok_embd = tok_embd                                                  # the student's (shared, frozen)
        m.output = output[ids.to(output.device)].detach()                      # draft-vocab rows
        self.m = m.to(device)
        self.m.tok_embd = tok_embd
        lut = torch.full((output.shape[0],), -1, dtype=torch.long); lut[ids] = torch.arange(ids.numel())
        self.register_buffer('lut', lut.to(device), persistent=False)
        self.K, self.decay = K, decay

    def loss(self, tok: torch.Tensor, h: torch.Tensor, plen: int):
        """tok [T] ids, h [T, 8192] student h_nextn (grad). Returns (weighted loss, per-depth CE, per-depth top1)."""
        T = tok.shape[0]
        ys = self.m.chain(tok, h, self.K)
        p = torch.arange(T, device=tok.device)
        tot, ce, acc = 0.0, [], []
        for d, y in enumerate(ys, 1):
            valid = (p - d + 1 >= 0) & (p + 1 >= plen) & (p + 1 < T)
            idx = valid.nonzero().squeeze(1)
            tgt = self.lut[tok[(idx + 1).clamp_max(T - 1)]]
            keep = tgt >= 0; idx, tgt = idx[keep], tgt[keep]
            if idx.numel() == 0:
                ce.append(0.0); acc.append(0.0); continue
            lg = F.linear(y[idx], self.m.output).float()                          # ys are head outputs already
            l = F.cross_entropy(lg, tgt)
            tot = tot + self.decay ** (d - 1) * l
            ce.append(float(l)); acc.append(float((lg.argmax(-1) == tgt).float().mean()))
        return tot, ce, acc


class GenSeqs:
    """generated sequences from the MTP shards; windows of n tokens that end inside the response."""
    def __init__(self, n=512, hold_out=2, seed=0):
        self.rows = []
        for d in sorted(glob.glob(f'{SHARDS}/s*/meta.json')):
            for m in json.load(open(d)):
                if m['n'] - m['plen'] >= 64: self.rows.append((m['tokens'], m['plen'], m['task']))
        rnd = random.Random(seed); rnd.shuffle(self.rows)
        self.val, self.train = self.rows[:hold_out * 48], self.rows[hold_out * 48:]
        for x in filter(None, os.environ.get('MTP_EXTRA_SHARDS', '').split(':')):   # extra rows: train only, val unchanged
            for d in sorted(glob.glob(f'{x}/s*/meta.json')):
                for m in json.load(open(d)):
                    if m['n'] - m['plen'] >= 64: self.train.append((m['tokens'], m['plen'], m['task']))
        self.n, self.rnd = n, rnd

    def window(self, row, det=False):
        tok, plen = row[0], row[1]; n = self.n
        hi = max(0, len(tok) - n); lo = max(0, min(hi, plen - n // 4))
        s = lo if det or hi <= lo else self.rnd.randint(lo, hi)
        w = tok[s:s + n]
        return torch.tensor(w, dtype=torch.long), max(0, plen - s)

    def sample(self):
        return self.window(self.rnd.choice(self.train))


@torch.no_grad()
def chain_accept(fm: 'FrozenMTP', tok, h, plen, rules=(('p08', 7, 0.8), ('p09', 7, 0.9), ('k3', 3, 0.0))):
    """phone rule (engine/nord/draft.c mt_draft): draft 1 always; draft i+1 only if draft i's max-prob over the draft
    vocab >= pth (pth 0 = no stop); at most K drafts. accepted = leading matches among the drafts made.
    Returns {rule: mean accepted over response anchors}."""
    T = tok.shape[0]
    ys = fm.m.chain(tok, h, fm.K)
    ids = torch.from_numpy(np.fromfile(VOCAB, np.int32).astype(np.int64))[:fm.m.output.shape[0]].to(tok.device)
    preds, conf = [], []
    for y in ys:
        pm, am = F.linear(y, fm.m.output).float().softmax(-1).max(-1)
        preds.append(ids[am]); conf.append(pm)
    preds = torch.stack(preds, 0); conf = torch.stack(conf, 0)                     # (K, T): index by position p
    a = torch.arange(T, device=tok.device)
    sel = (a >= max(plen - 1, 0)) & (a + fm.K < T)
    out = {}
    for name, K, pth in rules:
        alive = torch.ones(T, dtype=torch.bool, device=tok.device); made = alive.clone()
        acc = torch.zeros(T, device=tok.device)
        for d in range(1, K + 1):
            p = a + d - 1; v = p + 1 < T; pc = p.clamp_max(T - 1)
            ok = torch.zeros(T, dtype=torch.bool, device=tok.device)
            ok[v] = preds[d - 1, p[v]] == tok[p[v] + 1]
            alive &= ok & made; acc += alive.float()
            if pth > 0: made = made & (conf[d - 1, pc] >= pth)
        out[name] = float(acc[sel].mean()) if sel.any() else 0.0
    return out
