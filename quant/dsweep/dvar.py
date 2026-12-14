#!/usr/bin/env python3
"""Dense-group bit sweep on the fq-r9c stand-in (fake-quant: phone values as Q8_0/BF16 slots llama-perplexity reads).
usage: dvar.py WORK.gguf [GROUP=TYPE ...]
  WORK must be a byte copy of fq-r9c.gguf. Every tensor of every sweep group is first restored from fq-r9c (= live phone
  values), then each GROUP=TYPE tensor is replaced by dequant(ggml_quantize(TYPE, Q8 source, imatrix)) written into its slot.
  GROUP: qkv (attn_qkv_gate), ssmout (ssm_out), head (output.weight), hc (hc_{attn,ffn}_{up,down_inject}),
         attn (attn_q/k/v/output). TYPE: ggml name (iq3_s, iq3_xxs, iq2_xs, iq2_xxs, iq2_s, q3_k, q2_k, iq4_xs, iq4_nl, q4_0)."""
import sys, re, ctypes, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from gguf import GGUFReader, GGMLQuantizationType as QT
import gguf.quants

REF = '/data/nord/quant/fq-r9c.gguf'
SRC = '/data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf'
IMS = ['/home/admin1/nord-llm/calib/qwen4-nord.imatrix', '/data/nord/dense/imat-output.gguf']
GROUPS = {'qkv': r'^blk\.\d+\.attn_qkv_gate\.weight$', 'ssmout': r'^blk\.\d+\.ssm_out\.weight$', 'head': r'^output\.weight$',
          'hc': r'^blk\.\d+\.hc_(attn|ffn)_(up|down_inject)\.weight$', 'attn': r'^blk\.\d+\.attn_(q|k|v|output)\.weight$',
          'router': r'^blk\.\d+\.ffn_gate_inp\.weight$'}   # router: source = fq-r9c (trained e256 router), not the Q8 model
g = ctypes.CDLL('/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973/libggml-base.so')
class TT(ctypes.Structure):
    _fields_ = [('type_name', ctypes.c_char_p), ('blck_size', ctypes.c_int64), ('blck_size_interleave', ctypes.c_int64),
                ('type_size', ctypes.c_size_t), ('is_quantized', ctypes.c_bool), ('to_float', ctypes.c_void_p), ('from_float_ref', ctypes.c_void_p)]
g.ggml_get_type_traits.restype = ctypes.POINTER(TT); g.ggml_get_type_traits.argtypes = [ctypes.c_int]
g.ggml_quantize_chunk.restype = ctypes.c_size_t
g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
g.ggml_row_size.restype = ctypes.c_size_t; g.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
TOF = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)

def qdq(x, ty, imat):
    """x: (M,K) f32 -> dequant(quant(ty)) f32, multithreaded over row chunks (ctypes drops the GIL)."""
    M, K = x.shape; t = int(QT[ty.upper()]); rs = g.ggml_row_size(t, K)
    g.ggml_quantize_init(t)
    q = np.empty((M, rs), np.uint8); y = np.empty_like(x)
    tof = TOF(g.ggml_get_type_traits(t).contents.to_float)
    im = None if imat is None else np.ascontiguousarray(imat, np.float32)
    CH = 256
    def job(r0):
        r1 = min(M, r0 + CH); xs = np.ascontiguousarray(x[r0:r1])
        g.ggml_quantize_chunk(t, xs.ctypes.data, q[r0:r1].ctypes.data, 0, r1 - r0, K, None if im is None else im.ctypes.data)
        tof(q[r0:r1].ctypes.data, y[r0:r1].ctypes.data, (r1 - r0) * K)
    with ThreadPoolExecutor(24) as ex: list(ex.map(job, range(0, M, CH)))
    return y


def qdq_qr(x, imat, bits):
    """nord Q3R/Q2R (tools/requant fit_block): affine d*l+m per 64-wide block, fp16 d/m, imatrix-weighted, 37 scale tries."""
    nq = (1 << bits) - 1; M, K = x.shape; y = np.empty_like(x)
    imp = np.ones(K, np.float32) if imat is None else np.asarray(imat, np.float32)
    def job(r0):
        r1 = min(M, r0 + 512); xr = x[r0:r1]; s2 = 2 * (xr.astype(np.float64) ** 2).mean(1, keepdims=True)
        w = (imp[None, :] * np.sqrt(s2 + xr.astype(np.float64) ** 2) + 1e-12).reshape(-1, 64)
        xb = xr.reshape(-1, 64).astype(np.float64)
        mn = xb.min(1, keepdims=True); mx = xb.max(1, keepdims=True); rng = mx - mn; flat = rng[:, 0] < 1e-12; rng[flat] = 1
        best = np.full(len(xb), np.inf); bd = np.zeros(len(xb)); bm = mn[:, 0].copy()
        sw = w.sum(1); sx = (w * xb).sum(1)
        for i in range(37):
            l = np.clip(np.rint((-0.9 + 0.05 * i + nq) / rng * (xb - mn)), 0, nq)
            sl = (w * l).sum(1); sl2 = (w * l * l).sum(1); sxl = (w * xb * l).sum(1)
            D = sw * sl2 - sl * sl; ok = D > 0; Ds = np.where(ok, D, 1)
            d = ((sw * sxl - sx * sl) / Ds).astype(np.float32).astype(np.float16).astype(np.float64)
            m = ((sl2 * sx - sl * sxl) / Ds).astype(np.float32).astype(np.float16).astype(np.float64)
            dz = np.where(d == 0, 1, d)
            l2 = np.where(d[:, None] != 0, np.clip(np.rint((xb - m[:, None]) / dz[:, None]), 0, nq), 0)
            err = (w * (d[:, None] * l2 + m[:, None] - xb) ** 2).sum(1); err[~ok] = np.inf
            b = err < best; best[b] = err[b]; bd[b] = d[b]; bm[b] = m[b]
        bd[flat] = 0; bm[flat] = mn[flat, 0]
        dz = np.where(bd == 0, 1, bd)
        l = np.where(bd[:, None] != 0, np.clip(np.rint((xb - bm[:, None]) / dz[:, None]), 0, nq), 0)
        y[r0:r1] = (bd[:, None] * l + bm[:, None]).reshape(r1 - r0, K).astype(np.float32)
    with ThreadPoolExecutor(16) as ex: list(ex.map(job, range(0, M, 512)))
    return y

def enc(y, slot):
    if slot == QT.Q8_0:
        M, K = y.shape; t = int(QT.Q8_0); out = np.empty((M, g.ggml_row_size(t, K)), np.uint8)
        def job(r0):
            r1 = min(M, r0 + 4096); ys = np.ascontiguousarray(y[r0:r1])
            g.ggml_quantize_chunk(t, ys.ctypes.data, out[r0:r1].ctypes.data, 0, r1 - r0, K, None)
        with ThreadPoolExecutor(24) as ex: list(ex.map(job, range(0, M, 4096)))
        return out
    if slot == QT.BF16:
        u = y.view(np.uint32); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    if slot == QT.F32: return y
    raise TypeError(slot)

def main():
    work = sys.argv[1]; sets = dict(a.split('=') for a in sys.argv[2:])
    for k in sets: assert k in GROUPS, k
    WR = GGUFReader(work, 'r+'); W = {t.name: t for t in WR.tensors}
    R = {t.name: t for t in GGUFReader(REF).tensors}
    S = {t.name: t for t in GGUFReader(SRC).tensors}
    IM = {}
    for p in IMS:
        for t in GGUFReader(p).tensors: IM.setdefault(t.name, t)
    t0 = time.time(); nset = 0; nres = 0
    for name, t in W.items():
        grp = next((k for k, rx in GROUPS.items() if re.search(rx, name)), None)
        if grp is None: continue
        dst = np.asarray(t.data).view(np.uint8)
        if grp not in sets:
            dst[...] = np.asarray(R[name].data).view(np.uint8).reshape(dst.shape); nres += 1; continue
        s = R[name] if grp == 'router' else S[name]; K = int(s.shape[0]); M = int(np.prod([int(v) for v in s.shape[1:]]))
        x = gguf.quants.dequantize(np.asarray(s.data), s.tensor_type).reshape(M, K).astype(np.float32)
        imat = None
        if name + '.in_sum2' in IM:
            s2 = np.asarray(IM[name + '.in_sum2'].data, np.float32).reshape(-1)
            c = float(np.asarray(IM[name + '.counts'].data).reshape(-1)[0]) if name + '.counts' in IM else 1.0
            imat = s2 / max(c, 1.0)
        elif sets[grp].lower() in ('iq2_xxs', 'iq2_xs', 'iq1_s', 'iq1_m'):
            raise SystemExit(f'{name}: no imatrix for {sets[grp]}')
        y = qdq_qr(x, imat, 3 if sets[grp].lower() == "q3r" else 2) if sets[grp].lower() in ("q3r", "q2r") else qdq(x, sets[grp], imat)
        rel = float(np.sqrt(((y - x) ** 2).sum() / (x ** 2).sum()))
        dst[...] = enc(y, t.tensor_type).view(np.uint8).reshape(dst.shape); nset += 1
        if nset <= 2 or nset % 10 == 0: print(f'{name} {sets[grp]} rel_err {rel:.4f} imat {imat is not None} {time.time()-t0:.0f}s', flush=True)
    WR.data.flush()
    print(f'set {nset} tensors {sets}, restored {nres} from fq-r9c, {time.time()-t0:.0f}s', flush=True)

main()
