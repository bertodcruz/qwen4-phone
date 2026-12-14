# Batched reference for nvq2_rows_batch: decode one expert of an .nvq file (documented layout, independent of the kernel),
# quantize N random tokens to ACT_Q8K exactly as engine quant.c, write y = W @ dequant(x_n) for every token.
# usage: nvq_ref_batch.py FILE.nvq LAYER WHICH(0 gate,1 up,2 down) EXPERT N OUT.bin
import sys, struct, numpy as np
path, layer, which, e, N, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
f = open(path, 'rb'); hdr = f.read(16); magic, ver, nl, ne = struct.unpack('<4sIII', hdr); assert magic == b'NVQ2'
f.seek(16 + 24 * (3 * layer + which)); M, K, off, bpe = struct.unpack('<IIQQ', f.read(24))
f.seek(off + e * bpe); blob = np.frombuffer(f.read(bpe), np.uint8)
books = blob[:512].view(np.int8).reshape(16, 2, 16).astype(np.float64)
nch = K // 64; stride = 2 + nch + K // 4
rows = blob[512:].reshape(M, stride)
D = rows[:, :2].copy().view(np.float16).astype(np.float64)[:, 0]
meta = rows[:, 2:2 + nch]; codes = rows[:, 2 + nch:].reshape(M, nch, 16)
s = (meta & 15).astype(np.float64) + 1; b = meta >> 4
lo = codes & 15; hi = codes >> 4
bk = books[b]
g = lambda c, idx: np.take_along_axis(bk[:, :, c, :], idx.astype(np.int64), -1)
W = np.zeros((M, nch, 64))
W[:, :, 0:16] = g(0, lo); W[:, :, 16:32] = g(1, lo); W[:, :, 32:48] = g(0, hi); W[:, :, 48:64] = g(1, hi)
W = (W * s[..., None] * D[:, None, None]).reshape(M, K)
rng = np.random.default_rng(7); nb = K // 256
XQ = np.zeros((N, K), np.int8); XD = np.zeros((N, nb), np.float32); Y = np.zeros((N, M), np.float32)
for n in range(N):
    x = (rng.standard_normal(K) * (1 + 3 * (rng.random(K) < 0.01))).astype(np.float32)
    for i in range(nb):
        xb = x[256 * i:256 * i + 256]; mx = xb[np.argmax(np.abs(xb))]; isc = np.float32(-127.0) / mx
        XQ[n, 256 * i:256 * i + 256] = np.clip(np.rint(isc * xb), -127, 127).astype(np.int8); XD[n, i] = np.float32(1.0) / isc
    xdq = (XQ[n].astype(np.float64).reshape(nb, 256) * XD[n].astype(np.float64)[:, None]).reshape(K)
    Y[n] = W @ xdq
open(out, 'wb').write(struct.pack('<III', M, K, N) + blob.tobytes() + XQ.tobytes() + XD.tobytes() + Y.tobytes())
print('wrote', out, M, K, N, 'y0[:3]', Y[0, :3])
