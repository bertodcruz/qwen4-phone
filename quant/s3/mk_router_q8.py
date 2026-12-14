"""router-e256.gguf (F32 routers) -> router-e256-q8.gguf (same names, Q8_0), and helpers to put Q8-rounded router weights
into an fq gguf's F32 router slots (weight rounding only; the phone's Q8 activation quantisation is not modelled).
usage: mk_router_q8.py make OUT.gguf | mk_router_q8.py apply FQ.gguf {q8|f32}"""
import sys
import numpy as np
import gguf
from gguf import GGUFReader, GGMLQuantizationType as QT

SRC = '/data/nord/router-e256.gguf'


def make(out):
    r = GGUFReader(SRC)
    w = gguf.GGUFWriter(out, arch=r.fields['general.architecture'].contents() if 'general.architecture' in r.fields else 'qwen4exp')
    for f in r.fields.values():
        if f.name.startswith('GGUF.') or f.name == 'general.architecture': continue
        sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(f.name, f.contents(), f.types[0], sub_type=sub)
    for t in r.tensors:
        x = np.array(t.data, dtype=np.float32).reshape([int(s) for s in reversed(t.shape)])
        q = gguf.quants.quantize(x, QT.Q8_0)
        w.add_tensor(t.name, q, raw_shape=q.shape, raw_dtype=QT.Q8_0)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    chk = {t.name: t for t in GGUFReader(out).tensors}
    err = max(float(np.abs(gguf.quants.dequantize(np.asarray(chk[t.name].data), QT.Q8_0).reshape(-1) - np.asarray(t.data).reshape(-1)).max())
              for t in r.tensors)
    print(f'wrote {out}: {len(r.tensors)} Q8_0 routers, max |dw| {err:.2e}')


def apply(fq, mode):
    src = {t.name: t for t in GGUFReader(SRC).tensors}
    dst = GGUFReader(fq, 'r+'); n = 0
    for t in dst.tensors:
        if t.name not in src: continue
        assert t.tensor_type == QT.F32, (t.name, t.tensor_type.name)
        x = np.array(src[t.name].data, dtype=np.float32).reshape(-1, int(t.shape[0]))
        if mode == 'q8':
            x = gguf.quants.dequantize(gguf.quants.quantize(x, QT.Q8_0), QT.Q8_0).reshape(x.shape)
        np.asarray(t.data).reshape(-1)[...] = x.reshape(-1); n += 1
    dst.data.flush(); print(f'{fq}: {n} routers set to {mode}')


if __name__ == '__main__':
    make(sys.argv[2]) if sys.argv[1] == 'make' else apply(sys.argv[2], sys.argv[3])
