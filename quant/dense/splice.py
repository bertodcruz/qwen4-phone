#!/usr/bin/env python3
# usage: splice.py IN.gguf OUT.gguf REGEX QTYPE   (QTYPE: BF16 | Q8_0 | Q4_0 | Q4_1)
# Copies IN to OUT, re-encoding tensors whose name matches REGEX (from their dequantized/F32 data) to QTYPE.
# Used for ffn_gate_inp (router), which llama-quantize refuses to quantize.
import sys, re
sys.path.insert(0, '/home/admin1/nord-llm/llama.cpp/gguf-py')
import numpy as np, gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q
src, dst, rx, qt = sys.argv[1], sys.argv[2], re.compile(sys.argv[3]), Q[sys.argv[4]]
r = GGUFReader(src)
arch = r.get_field('general.architecture').contents()
w = GGUFWriter(dst, arch, endianess=r.endianess)
for f in r.fields.values():
    if f.name == 'general.architecture' or f.name.startswith('GGUF.'): continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)
datas = []
for t in r.tensors:
    d = t.data
    if rx.search(t.name):
        x = gguf.quants.dequantize(d, t.tensor_type) if t.tensor_type != Q.F32 else np.asarray(d)
        d = gguf.quants.quantize(x.astype(np.float32), qt)
        w.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, qt)
        print('requant', t.name, t.tensor_type.name, '->', qt.name, d.nbytes, flush=True)
    else:
        w.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, t.tensor_type)
    datas.append(d)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for d in datas: w.write_tensor_data(d, tensor_endianess=r.endianess)
w.close()
print('done')
