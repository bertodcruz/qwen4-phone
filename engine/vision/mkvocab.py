# copy every metadata key of the model gguf into a tensor-less gguf (vocab-only load for the vision helper)
import sys; import os; sys.path.insert(0, os.path.join(os.environ.get('LLAMA_CPP', 'llama.cpp'), 'gguf-py'))   # LLAMA_CPP=path to a llama.cpp checkout
import gguf
src, dst = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(src)
arch = r.fields['general.architecture'].contents()
w = gguf.GGUFWriter(dst, arch)
for k, f in r.fields.items():
    if k.startswith('GGUF.') or k == 'general.architecture': continue
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        w.add_key_value(k, f.contents(), t, sub_type=f.types[1] if len(f.types) > 1 else None)
    else:
        w.add_key_value(k, f.contents(), t)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
