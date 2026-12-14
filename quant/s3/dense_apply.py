"""Write trained fp16 Q4_0/Q4_K block headers (npz from train_kd.py --dense-out) into a gguf, in place.
usage: dense_apply.py HEADERS.npz TARGET.gguf"""
import sys
import numpy as np
from gguf import GGUFReader
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import QHDR

hdr = np.load(sys.argv[1])
r = GGUFReader(sys.argv[2], 'r+')
G = {t.name: t for t in r.tensors}
n = 0
for name in hdr.files:
    t = G[name]; be, bb, nh = QHDR[t.tensor_type.name]
    raw = np.asarray(t.data).view(np.uint8)
    blk = raw.reshape(-1, bb)
    h = hdr[name]; assert h.shape == (blk.shape[0], nh) and h.dtype == np.float16, (name, h.shape, h.dtype)
    blk[:, :2 * nh] = h.view(np.uint8).reshape(blk.shape[0], 2 * nh)
    n += 1
r.data.flush()
print(f'wrote headers of {n} tensors into {sys.argv[2]}')
