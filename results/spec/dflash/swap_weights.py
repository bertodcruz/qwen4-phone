"""Build a DFlash2 GGUF for incoai's fine-tune by reusing unsloth's RadixArk GGUF as the template
(same architecture, metadata and tokenizer) and swapping in incoai's safetensors weights.
The name mapping is checked first: RadixArk safetensors must reproduce the template's tensors.
usage: python -I swap_weights.py TEMPLATE.gguf RADIX.safetensors NEW.safetensors OUT.gguf"""
import sys
sys.path.insert(0, "/home/admin1/nord-llm/llama.cpp/gguf-py")
import numpy as np
from safetensors.numpy import load_file
from safetensors import safe_open
import torch
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q
from gguf.quants import quantize, dequantize

tpl, radix_p, new_p, out_p = sys.argv[1:5]

def load(p):
    d = {}
    with safe_open(p, "pt") as f:
        for k in f.keys():
            d[k] = f.get_tensor(k).float().numpy()
    return d

radix, new = load(radix_p), load(new_p)
name_map = {
    "enc.output_norm.weight": "hidden_norm.weight",
    "fc.weight": "fc.weight",
    "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}
blk = {
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "attn_k.weight": "self_attn.k_proj.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_norm.weight": "input_layernorm.weight", "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight", "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_v.weight": "self_attn.v_proj.weight", "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight", "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
}
def st_name(g):
    if g in name_map:
        return name_map[g]
    _, i, rest = g.split(".", 2)
    return f"layers.{i}.{blk[rest]}"

r = GGUFReader(tpl)
w = GGUFWriter(out_p, arch=r.fields["general.architecture"].contents(), endianess=gguf.GGUFEndian.LITTLE)
for f in r.fields.values():
    if f.name.startswith("GGUF.") or f.name == "general.architecture":
        continue
    vt = f.types[0]
    if vt == gguf.GGUFValueType.ARRAY:
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1])
    else:
        w.add_key_value(f.name, f.contents(), vt)
w.add_string("general.name", "incoai Qwen4-35B-A3B-DFlash2 (weights swapped into unsloth template)")

maxerr = 0.0
for t in r.tensors:
    sn = st_name(t.name)
    shape = tuple(int(x) for x in reversed(t.shape))  # numpy order
    tt = t.tensor_type
    deq = dequantize(t.data, tt).reshape(shape)
    ref = radix[sn].reshape(shape)
    rel = float(np.abs(deq - ref).max() / (np.abs(ref).max() + 1e-12))
    maxerr = max(maxerr, rel)
    if rel > 0.02:
        raise SystemExit(f"mapping check failed for {t.name} <- {sn}: rel err {rel}")
    data = new[sn].reshape(shape).astype(np.float32)
    if tt == Q.F32:
        w.add_tensor(t.name, data)
    else:
        w.add_tensor(t.name, quantize(data, tt), raw_dtype=tt)
print("mapping ok, max rel err vs template", maxerr)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out_p)
