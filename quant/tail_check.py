import sys, numpy as np, torch
sys.path.insert(0,'/home/admin1/nord-llm/quant')
from vq import *
from gguf import GGUFReader
from gguf.quants import dequantize
src={t.name:t for t in GGUFReader(SRC).tensors}; im={t.name:t for t in GGUFReader(IMAT).tensors}
b2={t.name:t for t in GGUFReader('/data/nord/quant/b2-iq2xxs.gguf').tensors}
fa={t.name:t for t in GGUFReader('/data/nord/quant/fq-A.gguf').tensors}
for L,ty in [(20,'gate'),(20,'down'),(0,'down'),(39,'down'),(0,'gate')]:
    n=f'blk.{L}.ffn_{ty}_exps.weight'; W=load_q8(src[n]); E,R,C=W.shape
    imp,cnt=imatrix_weights(im,n,E,C)
    t=b2[n]; Wx=torch.from_numpy(dequantize(np.asarray(t.data),t.tensor_type).reshape(E,R,C).astype(np.float32)).to(dev)
    Wv=load_q8(fa[n])
    for nm,Wh in [('iq2xxs',Wx),('v2k4',Wv)]:
        D=W-Wh; I=imp.unsqueeze(1)
        row=((I*D*D).sum(-1)/(I*W*W).sum(-1).clamp_min(1e-30)).flatten()
        q=torch.quantile(row[torch.randperm(row.numel(),device=dev)[:1<<22]],torch.tensor([0.5,0.9,0.99,0.999],device=dev))
        # 32-group level
        g=((I*D*D).view(E,R,C//32,32).sum(-1)/(I*W*W).view(E,R,C//32,32).sum(-1).clamp_min(1e-30)).flatten()
        qg=torch.quantile(g[torch.randperm(g.numel(),device=dev)[:1<<22]],torch.tensor([0.5,0.9,0.99],device=dev))
        print(L,ty,nm,'tot %.4f'%((I*D*D).sum()/(I*W*W).sum()),'row p50/90/99/99.9',[round(float(v),3) for v in q],'grp p50/90/99',[round(float(v),3) for v in qg])
