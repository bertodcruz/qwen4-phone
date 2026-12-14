"""Train the deployed MTP head's dense part on the exact r9 trunk (frozen), routed experts frozen as deployed (Q2R).

Phone path: trunk = nord-v0-e192 + router-e256 + d4-hc + d-qkv-iq4 with v3hi NVQ2 experts (r9); head = nord-mtp2-q8d dense
+ mtp2-exp-q2r experts; draft vocab = nord-draft-vocab.bin. Sequences: windows of the MTP shards' generated text.

Targets are the TRUNK's own next-token distribution (renormalised over the draft vocab) at every position: what the
phone verifies drafts against. The phone only ever drafts on top of tokens the trunk emitted, so a chain position counts
only where the window's input tokens equal the trunk's greedy tokens (mask depends on the trunk alone: same for every
head, so comparisons are fair).

loss = sum_d 0.8^(d-1) * KL(trunk_draftvocab[p] || head_d[p]) over valid (anchor, depth)
metric = accepted drafts per anchor under the phone rule (draft.c): p09 (K7, pth .9), p08 (K7, pth .8), k3 (K3, no stop),
         drafts vs the trunk's greedy token; split all/code/chat.
usage: train_mtp_head.py OUT_PREFIX [--steps 300 --lr 2e-5 --bsz 4 --val-every 50]
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import build                                   # noqa: E402
import mtp_loss as ML                                         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--steps', type=int, default=300); ap.add_argument('--lr', type=float, default=2e-5)
ap.add_argument('--bsz', type=int, default=4); ap.add_argument('--val-every', type=int, default=50)
ap.add_argument('--len', type=int, default=512); ap.add_argument('--decay', type=float, default=0.8)
ap.add_argument('--head', default=ML.DENSE, help='MTP dense gguf to start from')
ap.add_argument('--eval-only', action='store_true')
ap.add_argument('--train-router', action='store_true')
ap.add_argument('--pth', type=float, default=0.9)
ap.add_argument('--floor', type=float, default=0.05, help='chain target: minimum weight of a non-surviving position')
ap.add_argument('--target', default='greedy', choices=('greedy', 'kl', 'chain'), help='greedy: CE to the trunk greedy token (what the phone verifies); kl: match the trunk distribution')
a = ap.parse_args()
torch.manual_seed(0); random.seed(0)
log = open(a.out + '.jsonl', 'a')
def emit(**k):
    s = json.dumps(k); print(s, flush=True); log.write(s + '\n'); log.flush()

t0 = time.time()
R9 = dict(gguf_path='/data/nord/nord-v0-e192.gguf',
          overrides=['/data/nord/router-e256.gguf', '/data/nord/dq/d4-hc.gguf', '/data/nord/dq/d-qkv-iq4.gguf'])
trunk, cfg = build('/data/nord/quant/qwen4-experts-nvq2-v3hi.nvq', train_s=False, **R9)
for p in trunk.parameters(): p.requires_grad_(False)
trunk.eval()
_H = {}
trunk.model.hyper_connection_mixer.register_forward_pre_hook(lambda mod, args: _H.__setitem__('h', args[0]))

ML.DENSE = a.head
fm = ML.FrozenMTP(trunk.model.embed_tokens.weight.detach(), trunk.lm_head.weight.detach(), K=7)
m = fm.m
EXP = ('gate_exps', 'up_exps', 'down_exps')
train_p = [p for n, p in m.named_parameters() if n not in EXP and (a.train_router or n != 'router')]
for n, p in m.named_parameters():
    p.requires_grad_(n not in EXP and (a.train_router or n != 'router'))
    if p.requires_grad: p.data = p.data.float()               # fp32 master weights for the trained part
ids = torch.from_numpy(np.fromfile(ML.VOCAB, np.int32).astype(np.int64))[:m.output.shape[0]].cuda()
lut = fm.lut
gens = ML.GenSeqs(a.len)
opt = torch.optim.AdamW(train_p, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
emit(event='start', build_s=round(time.time() - t0), trainable=sum(p.numel() for p in train_p),
     n_train=len(gens.train), n_val=len(gens.val), gpu_gib=round(torch.cuda.memory_allocated() / 2**30, 1), args=vars(a))


@torch.no_grad()
def trunk_pass(tok):
    """h_nextn [T, 8192], greedy g [T] (full vocab), target log-probs over the draft vocab [T, Vd]."""
    lg = trunk(input_ids=tok.unsqueeze(0).cuda(), use_cache=False).logits[0].float()
    h = _H.pop('h')[0]
    g = lg.argmax(-1)
    tlp = F.log_softmax(lg[:, ids], -1)
    return h, g, tlp


def consistent(tok, g, T, K):
    """ok[d-1, p]: the chain for depth d at position p (anchor a = p-d+1) was fed only trunk-greedy tokens:
    tok[j+1] == g[j] for j in a .. p-1."""
    c = torch.zeros(T, dtype=torch.long, device=g.device)
    c[:-1] = (tok[1:].cuda() == g[:-1]).long()
    cs = torch.cat([torch.zeros(1, dtype=torch.long, device=g.device), c.cumsum(0)])   # cs[i] = sum c[0:i]
    p = torch.arange(T, device=g.device); out = []
    for d in range(1, K + 1):
        a0 = p - d + 1
        ok = (a0 >= 0) & ((cs[p] - cs[a0.clamp_min(0)]) == (d - 1))
        out.append(ok)
    return torch.stack(out, 0)


def window_loss(tok, plen):
    T = tok.shape[0]
    h, g, tlp = trunk_pass(tok)
    ok = consistent(tok, g, T, fm.K)
    resp = torch.arange(T, device=g.device) - torch.arange(1, fm.K + 1, device=g.device)[:, None] + 1 >= max(plen - 1, 0)
    ys = m.chain(tok.cuda(), h, fm.K)
    tot, n = 0.0, 0
    if a.target == 'chain':                        # survival under the phone rule, from the current head (no grad)
        with torch.no_grad():
            hit = []
            for y in ys:
                pm, am = F.linear(y, m.output.to(y.dtype)).float().softmax(-1).max(-1)
                hit.append((ids[am] == g) & (pm >= a.pth))
            surv = [torch.ones(T, device=g.device)]
            for d in range(2, fm.K + 1):           # depth d at p needs depth d-1 at p-1 to have hit, and its own survival
                prev = torch.zeros(T, device=g.device); prev[1:] = (surv[-1] * hit[d - 2].float())[:-1]
                surv.append(prev)
    for d, y in enumerate(ys, 1):
        sel = (ok[d - 1] & resp[d - 1]).nonzero().squeeze(1)
        if sel.numel() == 0: continue
        if a.target in ('greedy', 'chain'):
            tg = lut[g[sel]]; keep = tg >= 0; sel, tg = sel[keep], tg[keep]   # greedy token must be draftable
            if sel.numel() == 0: continue
            lp = F.log_softmax(F.linear(y[sel], m.output.to(y.dtype)).float(), -1)
            if a.target == 'greedy':
                l = F.nll_loss(lp, tg)
            else:
                w = surv[d - 1][sel].clamp_min(a.floor)
                l = (w * F.nll_loss(lp, tg, reduction='none')).sum() / w.sum()
        else:
            lp = F.log_softmax(F.linear(y[sel], m.output.to(y.dtype)).float(), -1)
            t = tlp[sel]
            l = (t.exp() * (t - lp)).sum(-1).mean()
        tot = tot + a.decay ** (d - 1) * l; n += sel.numel()
    return tot, n


@torch.no_grad()
def window_accept(tok, plen, rules=(('p09', 7, 0.9), ('p08', 7, 0.8), ('k3', 3, 0.0))):
    T = tok.shape[0]
    h, g, _ = trunk_pass(tok)
    ok = consistent(tok, g, T, fm.K)
    ys = m.chain(tok.cuda(), h, fm.K)
    preds, conf = [], []
    for y in ys:
        pm, am = F.linear(y, m.output.to(y.dtype)).float().softmax(-1).max(-1)
        preds.append(ids[am]); conf.append(pm)
    a_ = torch.arange(T, device=g.device)
    anchors = (a_ >= max(plen - 1, 0)) & (a_ + fm.K < T)
    out = {}
    for name, K, pth in rules:
        alive = torch.ones(T, dtype=torch.bool, device=g.device); made = alive.clone(); acc = torch.zeros(T, device=g.device)
        for d in range(1, K + 1):
            p = (a_ + d - 1).clamp_max(T - 1)
            hit = (preds[d - 1][p] == g[p]) & ok[d - 1][p]            # draft d matches the trunk, fed greedy-only inputs
            alive &= hit & made; acc += alive.float()
            if pth > 0: made = made & (conf[d - 1][p] >= pth)
        out[name] = float(acc[anchors].mean()) if anchors.any() else 0.0
    return out


def validate():
    m.eval(); res = []
    for r in gens.val:
        tok, plen = gens.window(r, det=True)
        res.append((r[2], window_accept(tok, plen)))
    m.train()
    out = {}
    for g_, keep in (('', lambda t: True), ('_code', lambda t: t in ('code', 'code_edit')), ('_chat', lambda t: t in ('chat', 'multiturn'))):
        xs = [x for t, x in res if keep(t)]
        for rule in res[0][1]:
            out[f'{rule}{g_}'] = round(float(np.mean([x[rule] for x in xs])), 4)
    return out


emit(event='val', step=0, **validate(), sec=round(time.time() - t0))
if a.eval_only: sys.exit(0)
m.train()
for step in range(1, a.steps + 1):
    opt.zero_grad(set_to_none=True); tl, tn = 0.0, 0
    for _ in range(a.bsz):
        tok, plen = gens.sample()
        l, n = window_loss(tok, plen)
        if n == 0: continue
        (l / a.bsz).backward(); tl += float(l) / a.bsz; tn += n
    torch.nn.utils.clip_grad_norm_(train_p, 1.0)
    opt.step()
    if step % 10 == 0: emit(event='step', step=step, loss=round(tl, 4), n=tn, sec=round(time.time() - t0))
    if step % a.val_every == 0 or step == a.steps:
        emit(event='val', step=step, **validate(), sec=round(time.time() - t0))
        torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if n not in EXP}, f'{a.out}-s{step}.pt')
emit(event='done', minutes=round((time.time() - t0) / 60, 1))
