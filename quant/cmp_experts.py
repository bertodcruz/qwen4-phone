import sys, json, numpy as np, torch
sys.path.insert(0,'/home/admin1/nord-llm/quant')
import vq
from vq import *
from gguf import GGUFReader
from gguf.quants import dequantize
src={t.name:t for t in GGUFReader(SRC).tensors}; im={t.name:t for t in GGUFReader(IMAT).tensors}
b2={t.name:t for t in GGUFReader('/data/nord/quant/b2-iq2xxs.gguf').tensors}
fa={t.name:t for t in GGUFReader('/data/nord/quant/fq-A.gguf').tensors}
for L,ty in [(20,'gate'),(20,'down'),(5,'up')]:
    n=f'blk.{L}.ffn_{ty}_exps.weight'; W=load_q8(src[n]); E,R,C=W.shape
    imp,cnt=imatrix_weights(im,n,E,C)
    impn=imp/imp.mean(1,keepdim=True)   # per-expert normalized (llama.cpp-style)
    t=b2[n]; Wx=torch.from_numpy(dequantize(np.asarray(t.data),t.tensor_type).reshape(E,R,C).astype(np.float32)).to(dev)
    Wv=load_q8(fa[n])
    def pe(Wh,w): return ((w.unsqueeze(1)*(W-Wh)**2).sum((1,2))/(w.unsqueeze(1)*W*W).sum((1,2)))
    ex,ev=pe(Wx,impn),pe(Wv,impn); o=torch.argsort(cnt,descending=True)
    for name,sl in [('top32',o[:32]),('mid',o[32:128]),('bottom128',o[128:])]:
        print(L,ty,name,'iq2xxs %.4f v2k4 %.4f'%(ex[sl].mean(),ev[sl].mean()))
    # unweighted plain mse rel
    print(L,ty,'plain-mse iq2xxs %.4f v2k4 %.4f'%(((W-Wx)**2).sum()/(W*W).sum(),((W-Wv)**2).sum()/(W*W).sum()))
