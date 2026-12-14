import sys,re,collections
sys.path.insert(0,'/home/admin1/nord-llm/llama.cpp/gguf-py')
from gguf import GGUFReader
r=GGUFReader(sys.argv[1])
S=collections.defaultdict(int);C=collections.Counter()
for t in r.tensors:
    n=re.sub(r'^blk\.\d+\.','',t.name); k=(n,t.tensor_type.name)
    S[k]+=int(t.n_bytes);C[k]+=1
for k,v in sorted(S.items(),key=lambda x:-x[1]): print('%-32s %-8s %3d %9.1f MB'%(k[0],k[1],C[k],v/1e6))
