# requantize the Qwen4 mmproj: 2D weights whose rows are a multiple of 32 -> Q8_0, the rest (ffn_down: 4304 cols) -> F16;
# norms, biases, patch and position embeddings unchanged.   python3 qmmproj.py IN.gguf OUT.gguf
import sys; import os; sys.path.insert(0, os.path.join(os.environ.get('LLAMA_CPP', 'llama.cpp'), 'gguf-py'))   # LLAMA_CPP=path to a llama.cpp checkout
import os, re, numpy as np, gguf
from gguf import quants
r = gguf.GGUFReader(sys.argv[1])
w = gguf.GGUFWriter(sys.argv[2], r.fields['general.architecture'].contents())
for k, f in r.fields.items():
    if k.startswith('GGUF.') or k == 'general.architecture': continue
    if k == 'general.file_type': w.add_key_value(k, int(gguf.LlamaFileType.MOSTLY_Q8_0), f.types[0]); continue
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY: w.add_key_value(k, f.contents(), t, sub_type=f.types[1])
    else: w.add_key_value(k, f.contents(), t)
nb = 0
for t in r.tensors:
    shape = [int(x) for x in t.shape][::-1]   # numpy order (rows, cols)
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        a = (t.data.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    else:
        a = np.asarray(t.data, dtype=np.float32).reshape(shape)
    if t.tensor_type == gguf.GGMLQuantizationType.BF16 and a.ndim == 2:
        if a.shape[1] % 32 == 0 and re.search(os.environ.get('Q8', '.'), t.name):
            q = quants.quantize(a, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(t.name, q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            q = a.astype(np.float16); w.add_tensor(t.name, q)
    else:
        q = a; w.add_tensor(t.name, q)
    nb += q.nbytes
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote %.1f MB" % (nb / 1e6))
