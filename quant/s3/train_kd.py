#!/usr/bin/env python3
"""Stage 3: end-to-end KL distillation of NVQ2 continuous parameters against Q8 llama.cpp logits.

Targets: llama-perplexity --kl-divergence-base files (n_ctx 512; the scored half of each chunk).
Loss per token: KL over the base's above-floor vocab + one bucket for the floor mass (llama.cpp clamps
log-probs below max-16 to one value, so those entries carry no per-token information).
Trainable: books, logD, s of every routed-expert tensor (codes fixed). Dense weights frozen.
The last --val-chunks chunks of every training file are validation only.

usage: train_kd.py IN.nvq OUT.nvq --data a.bin,b.bin,c.bin [--steps 600] [--lr 1e-3] [--no-s] [--log ..]
"""
import sys, json, time, struct, argparse, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import build, LogitsFile, NVQExperts

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--data', required=True)
ap.add_argument('--steps', type=int, default=600); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--no-s', action='store_true'); ap.add_argument('--val-chunks', type=int, default=8)
ap.add_argument('--val-every', type=int, default=100); ap.add_argument('--log'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--train-dense', action='store_true'); ap.add_argument('--dense-out', help='npz of trained fp16 Q4 headers')
ap.add_argument('--mtp-weight', type=float, default=0.0, help='lambda for the frozen deployed MTP draft loss (0 = off)')
ap.add_argument('--mtp-len', type=int, default=512)
ap.add_argument('--overrides', default='', help='comma list of ggufs whose tensors replace the trunk\'s by name (phone: router-e256, dense-t-qkv)')
ap.add_argument('--trunk', default=None, help='gguf whose dense (non-expert) weights the student uses, frozen')
a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)
log = open(a.log, 'a') if a.log else None
def emit(**k):
    s = json.dumps(k); print(s, flush=True)
    if log: log.write(s + '\n'); log.flush()

t0 = time.time()
model, cfg = build(a.inp, train_s=not a.no_s, train_dense=a.train_dense, overrides=[x for x in a.overrides.split(',') if x], **({'gguf_path': a.trunk} if a.trunk else {}))
for p in model.parameters(): p.requires_grad_(False)
nvq = [m for m in model.modules() if isinstance(m, NVQExperts)]
books = [t.books for m in nvq for t in (m.gate, m.up, m.down)]
logD = [t.logD for m in nvq for t in (m.gate, m.up, m.down)]
ss = [t.s for m in nvq for t in (m.gate, m.up, m.down)]
groups = [{'params': books, 'lr': a.lr * 0.5}, {'params': logD, 'lr': a.lr}]
if not a.no_s: groups.append({'params': ss, 'lr': a.lr * 10})
if a.train_dense: groups.append({'params': [d.g for d in model.dense_q], 'lr': a.lr})
for g in groups:
    for p in g['params']: p.requires_grad_(True)
opt = torch.optim.Adam(groups, betas=(0.9, 0.99))
fm = gens = None
if a.mtp_weight > 0:
    from mtp_loss import FrozenMTP, GenSeqs, chain_accept
    fm = FrozenMTP(model.model.embed_tokens.weight.detach(), model.lm_head.weight.detach())
    gens = GenSeqs(a.mtp_len)
    _H = {}
    model.model.hyper_connection_mixer.register_forward_pre_hook(lambda mod, args: _H.__setitem__('h', args[0]))

def mtp_term(tok, plen, grad=True):
    with torch.set_grad_enabled(grad):
        model(input_ids=tok.unsqueeze(0).cuda(), use_cache=False, logits_to_keep=1)
        h = _H.pop('h')[0]
        return fm.loss(tok.cuda(), h, plen) if grad else chain_accept(fm, tok.cuda(), h, plen)

model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.train()
files = [LogitsFile(p) for p in a.data.split(',')]
train = [(i, c) for i, f in enumerate(files) for c in range(f.n_chunk - a.val_chunks)]
val = [(i, c) for i, f in enumerate(files) for c in range(f.n_chunk - a.val_chunks, f.n_chunk)]
emit(event='start', build_s=round(time.time() - t0), train_chunks=len(train), val_chunks=len(val),
     n_params=sum(p.numel() for g in groups for p in g['params']), gpu_gib=round(torch.cuda.memory_allocated() / 2**30, 1))


def kd_loss(fi, c, grad=True):
    f = files[fi]
    ids = torch.from_numpy(f.tokens[c].astype(np.int64)).unsqueeze(0).cuda()
    with torch.set_grad_enabled(grad):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=f.n_ctx - f.first).logits[0, :-1].float()
        lp_t = F.log_softmax(logits, -1)                                   # (rows, vocab), predicts first+1..
        lp_b = f.logprobs(c)
        floor = lp_b <= lp_b.min(-1, keepdim=True).values + 1e-6
        p_b = lp_b.exp()
        kl_sup = (p_b * (lp_b - lp_t)).masked_fill(floor, 0).sum(-1)
        P_F = (p_b * floor).sum(-1).clamp_min(1e-12)
        Q_F = torch.logsumexp(lp_t.masked_fill(~floor, -1e30), -1)        # log of student floor mass
        kl = kl_sup + P_F * (torch.log(P_F) - Q_F)
        tgt = ids[0, f.first + 1:]
        top1 = (lp_t.argmax(-1) == lp_b.argmax(-1)).float().mean()
        nll = -lp_t.gather(1, tgt.unsqueeze(1)).mean()
    return kl.mean(), float(top1), float(nll)


def validate():
    model.eval(); res = []
    with torch.no_grad():
        for fi, c in val:
            k, t1, nl = kd_loss(fi, c, grad=False); res.append((float(k), t1, nl))
        mt = [(r[2], mtp_term(*gens.window(r, det=True), grad=False)) for r in gens.val] if fm else []
    model.train()
    r = np.array(res)
    out = dict(val_kl=float(r[:, 0].mean()), val_top1=float(r[:, 1].mean()), val_ppl=float(np.exp(r[:, 2].mean())))
    if mt:
        groups = {'': mt, '_code': [x for x in mt if x[0] in ('code', 'code_edit')], '_chat': [x for x in mt if x[0] in ('chat', 'multiturn')]}
        for rule in mt[0][1]:
            for g, xs in groups.items():
                if xs: out[f'mtp_{rule}{g}'] = round(float(np.mean([x[1][rule] for x in xs])), 4)
        out['n_code_chat_all'] = [len(groups['_code']), len(groups['_chat']), len(mt)]
    return out


emit(event='val', step=0, **validate(), sec=round(time.time() - t0))
order = []
for step in range(1, a.steps + 1):
    if not order: order = train[:]; random.shuffle(order)
    fi, c = order.pop()
    loss, t1, _ = kd_loss(fi, c)
    opt.zero_grad(set_to_none=True); loss.backward()
    ml = None
    if fm:
        ml, ce, dacc = mtp_term(*gens.sample()); (a.mtp_weight * ml).backward()
    opt.step()
    if step % 10 == 0: emit(event='step', step=step, kl=round(float(loss), 5), top1=round(t1, 4), sec=round(time.time() - t0),
                            **({'mtp': round(float(ml), 4), 'd_acc': [round(x, 3) for x in dacc]} if fm else {}))
    if step % a.val_every == 0 or step == a.steps:
        emit(event='val', step=step, **validate(), sec=round(time.time() - t0))

# export: same NVQ2 v1 layout as the input
with open(a.out, 'wb') as fo:
    fo.write(struct.pack('<4sIII', b'NVQ2', 1, len(nvq), 256)); dir_off = fo.tell(); fo.write(b'\0' * (len(nvq) * 3 * 24))
    ents = []
    for m in nvq:
        for t in (m.gate, m.up, m.down):
            blob = t.export_blob(); off = fo.tell(); fo.write(blob.tobytes())
            ents.append(struct.pack('<IIQQ', t.M, t.K, off, blob.shape[1]))
    fo.seek(dir_off); fo.write(b''.join(ents))
if a.train_dense:
    np.savez(a.dense_out, **{d.name: d.headers_fp16() for d in model.dense_q})
emit(event='done', out=a.out, minutes=round((time.time() - t0) / 60, 1))
