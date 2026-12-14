import sys, numpy as np, torch
sys.path.insert(0,'/home/admin1/nord-llm/quant')
from vq import *
from gguf import GGUFReader
from gguf.quants import dequantize
src={t.name:t for t in GGUFReader(SRC).tensors}; im={t.name:t for t in GGUFReader(IMAT).tensors}
b2={t.name:t for t in GGUFReader('/data/nord/quant/b2-iq2xxs.gguf').tensors}
fa={t.name:t for t in GGUFReader('/data/nord/quant/fq-A.gguf').tensors}
for L,ty in [(20,'gate'),(20,'down'),(5,'up'),(37,'down')]:
    n=f'blk.{L}.ffn_{ty}_exps.weight'; W=load_q8(src[n]); E,R,C=W.shape
    s2=torch.from_numpy(np.asarray(im[n+'.in_sum2'].data,dtype=np.float32).reshape(E,C).copy()).to(dev)
    s1=torch.from_numpy(np.asarray(im[n+'.in_sum'].data,dtype=np.float32).reshape(E,C).copy()).to(dev)
    cnt=torch.from_numpy(np.asarray(im[n+'.counts'].data,dtype=np.float32).reshape(E).copy()).to(dev).clamp_min(1)
    t=b2[n]; Wx=torch.from_numpy(dequantize(np.asarray(t.data),t.tensor_type).reshape(E,R,C).astype(np.float32)).to(dev)
    Wv=load_q8(fa[n])
    sig=(s2.unsqueeze(1)*W*W).sum()
    for nm,Wh in [('iq2xxs',Wx),('v2k4',Wv)]:
        D=W-Wh
        diag=(s2.unsqueeze(1)*D*D).sum()/sig
        mu=s1/cnt.unsqueeze(1)                       # mean activation per expert
        b=(D*mu.unsqueeze(1)).sum(-1)                # (E,R) systematic output offset
        bias=(cnt.unsqueeze(1)*b*b).sum()/sig        # energy from mean part (rank-1 term) vs diag
        meanD=(D.mean(),); 
        print(L,ty,nm,'diag %.4f  mean-term %.4f  (mean-term counts cross-col coherence; diag already includes mu_j^2 part)'%(diag,bias), 'meanDelta %.2e'%D.mean())
