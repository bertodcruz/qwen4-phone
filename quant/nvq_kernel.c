// NVQ2 (V2K4-F16) expert GEMV kernel for the nord engine. Drop-in for kernels.c (format NF_NVQ2, act ACT_Q8K).
// Mat.data -> expert blob: 512 B codebooks (16 books x [16 int8 c0][16 int8 c1]) then M rows of stride = 2 + K/64 + K/4:
//   fp16 D | K/64 meta (lo nibble s, hi nibble book) | K/4 code bytes   (see quant/nvq_convert.py)
// y[r] = scale * D_r * sum_blocks256 xd[blk] * sum_{chunks c in blk} (s_c+1) * dot64_c
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

static inline float nvq_h2f(const uint8_t *p) { __fp16 h; memcpy(&h, p, 2); return (float)h; }

// xq: int8 activations (natural order, K), xd: per-256 scales (ACT_Q8K)
static void nvq2_rows(const uint8_t *data, int K, const int8_t *xq, const float *xd, float *y, int ldy_unused, float scale, int r0, int r1) {
    (void)ldy_unused;
    const int nch = K / 64; const size_t stride = 2 + (size_t)nch + (size_t)K / 4;
    const int8_t *books = (const int8_t *)data; const uint8_t *rows = data + 512;
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = rows + (size_t)r * stride, *meta = row + 2, *codes = row + 2 + nch;
        float accf = 0.f;
        for (int b = 0; b < nch; b += 4) {               // 256-weight activation block
            int32x4_t acc = vdupq_n_s32(0);
            for (int c = b; c < b + 4 && c < nch; c++) {
                const uint8_t mb = meta[c]; const int8_t *cb = books + (mb >> 4) * 32;
                const int8x16_t t0 = vld1q_s8(cb), t1 = vld1q_s8(cb + 16);
                const uint8x16_t v = vld1q_u8(codes + c * 16), lo = vandq_u8(v, m4), hi = vshrq_n_u8(v, 4);
                const int8_t *xp = xq + c * 64;
                int32x4_t d = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(t0, lo), vld1q_s8(xp));
                d = vdotq_s32(d, vqtbl1q_s8(t1, lo), vld1q_s8(xp + 16));
                d = vdotq_s32(d, vqtbl1q_s8(t0, hi), vld1q_s8(xp + 32));
                d = vdotq_s32(d, vqtbl1q_s8(t1, hi), vld1q_s8(xp + 48));
                acc = vmlaq_n_s32(acc, d, 1 + (mb & 15));
            }
            accf += xd[b / 4] * (float)vaddvq_s32(acc);
        }
        y[r] = scale * nvq_h2f(row) * accf;
    }
}
