"""Make a llama.cpp-readable stand-in for the phone trunk: copy of fq-A (every dense tensor Q8_0 / F32 / BF16) with each
dense tensor replaced by the phone trunk's values (nord-v0-e192 + router-e256 + dense-t-qkv Q4S), requantized to the
slot's type. Experts are left as they are (write them per candidate with nvq_to_fq.py).
usage: mk_fq_phone.py TARGET.gguf   (TARGET must already be a copy of fq-A.gguf)"""
import sys, time
import numpy as np
import gguf.quants
from gguf import GGUFReader, GGMLQuantizationType as QT
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import gguf_tensor, read_nord_gguf

BASE = '/data/nord/nord-v0-e192.gguf'
import os
OVR = tuple(os.environ.get('OVR', '/data/nord/router-e256.gguf,/data/nord/dense-t-qkv.gguf').split(','))   # later file wins

src = {t.name: t for t in GGUFReader(BASE).tensors}
for ov in OVR:
    try:
        src.update({t.name: t for t in GGUFReader(ov).tensors})
    except ValueError:
        src.update(read_nord_gguf(ov))
    print('override', ov)
dst = GGUFReader(sys.argv[1], 'r+')
t0 = time.time(); n = 0
for t in dst.tensors:
    if 'exps' in t.name: continue
    s = src[t.name]
    if s.tensor_type.name == t.tensor_type.name and s.tensor_type.name in ('F32', 'BF16', 'Q8_0'):
        np.asarray(t.data).view(np.uint8)[...] = np.asarray(s.data).view(np.uint8).reshape(np.asarray(t.data).view(np.uint8).shape)
    else:
        rows = int(t.shape[1]) if len(t.shape) > 1 else 1
        CH = max(1, (1 << 26) // int(t.shape[0]))                         # dequant/requant in row chunks (PLE table: 160M rows)
        out = np.asarray(t.data).view(np.uint8).reshape(rows, -1)
        sd = np.asarray(s.data)
        for r0 in range(0, rows, CH):
            if s.tensor_type.name == 'Q4S':
                w = gguf_tensor(s).numpy() if r0 == 0 else w                 # small (qkv): whole tensor once
                blk = w[r0:r0 + CH]
            else:
                blk = gguf.quants.dequantize(np.ascontiguousarray(sd[r0:r0 + CH]), s.tensor_type).reshape(-1, int(t.shape[0]))
            blk = blk.astype(np.float32)
            if t.tensor_type == QT.Q8_0:
                enc = gguf.quants.quantize(blk, QT.Q8_0)
            elif t.tensor_type == QT.BF16:
                enc = (blk.view(np.uint32) + 0x7FFF + ((blk.view(np.uint32) >> 16) & 1) >> 16).astype(np.uint16)  # RNE
            elif t.tensor_type == QT.F32:
                enc = blk
            else:
                raise TypeError((t.name, t.tensor_type.name))
            out[r0:r0 + CH] = enc.view(np.uint8).reshape(blk.shape[0], -1)
    n += 1
dst.data.flush()
print(f'replaced {n} dense tensors with the phone trunk in {time.time() - t0:.0f}s')
