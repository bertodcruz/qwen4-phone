# Independent numpy decode of an .nvq expert (from the documented layout) + reference GEMV for the phone kernel check.
import sys, struct, numpy as np
f = open(sys.argv[1], 'rb'); buf = f.read()
magic, ver, nl, ne = struct.unpack_from('<4sIII', buf, 0); assert magic == b'NVQ2'
ents = [struct.unpack_from('<IIQQ', buf, 16 + 24 * i) for i in range(3)]   # file holds one layer (gate, up, down)
which, e = int(sys.argv[2]), int(sys.argv[3])
M, K, off, bpe = ents[which]
blob = np.frombuffer(buf, np.uint8, bpe, off + e * bpe)
books = blob[:512].view(np.int8).reshape(16, 2, 16).astype(np.float32)
nch = K // 64; stride = 2 + nch + K // 4
rows = blob[512:].reshape(M, stride)
D = rows[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
meta = rows[:, 2:2 + nch]; codes = rows[:, 2 + nch:].reshape(M, nch, 16)
s = (meta & 15).astype(np.float32) + 1; b = meta >> 4
lo = codes & 15; hi = codes >> 4
W = np.zeros((M, nch, 64), np.float32)
bk = books[b]                                        # (M,nch,2,16)
g = lambda c, idx: np.take_along_axis(bk[:, :, c, :], idx.astype(np.int64), -1)
W[:, :, 0:16] = g(0, lo); W[:, :, 16:32] = g(1, lo); W[:, :, 32:48] = g(0, hi); W[:, :, 48:64] = g(1, hi)
W = W * s[..., None] * D[:, None, None]; W = W.reshape(M, K)
rng = np.random.default_rng(1); x = rng.standard_normal(K).astype(np.float32)
nb = K // 256; xq = np.zeros(K, np.int8); xd = np.zeros(nb, np.float32)
for i in range(nb):                                  # ACT_Q8K quantization as in engine quant.c
    xb = x[256 * i:256 * i + 256]; mx = xb[np.argmax(np.abs(xb))]; isc = -127.0 / mx
    xq[256 * i:256 * i + 256] = np.clip(np.rint(isc * xb), -127, 127).astype(np.int8); xd[i] = 1.0 / isc
xdq = (xq.astype(np.float32).reshape(nb, 256) * xd[:, None]).reshape(K)
y = W @ xdq
open(sys.argv[4], 'wb').write(struct.pack('<II', M, K) + blob.tobytes() + xq.tobytes() + xd.tobytes() + y.astype(np.float32).tobytes())
print('wrote', M, K, 'y[:4]', y[:4])
