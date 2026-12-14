// Scalar emulation of exactly the NEON intrinsics nvqb_kernel.c uses, so the real kernel source can be checked on an x86
// host (no qemu here). Semantics follow the Arm ACLE definitions; build with -DNVQB_EMU.
#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef struct { int8_t v[16]; } int8x16_t;
typedef struct { uint8_t v[16]; } uint8x16_t;
typedef struct { int32_t v[4]; } int32x4_t;
typedef struct { int64_t v[2]; } int64x2_t;
typedef struct { float v[4]; } float32x4_t;
typedef struct { double v[2]; } float64x2_t;

#define EMU_RI(TO, FROM, name) static inline TO name(FROM a) { TO r; memcpy(&r, &a, 16); return r; }
EMU_RI(int32x4_t, int8x16_t, vreinterpretq_s32_s8)
EMU_RI(int64x2_t, int32x4_t, vreinterpretq_s64_s32)
EMU_RI(int8x16_t, int64x2_t, vreinterpretq_s8_s64)
EMU_RI(float64x2_t, float32x4_t, vreinterpretq_f64_f32)
EMU_RI(float32x4_t, float64x2_t, vreinterpretq_f32_f64)

static inline int8x16_t vld1q_s8(const int8_t *p) { int8x16_t r; memcpy(r.v, p, 16); return r; }
static inline uint8x16_t vld1q_u8(const uint8_t *p) { uint8x16_t r; memcpy(r.v, p, 16); return r; }
static inline int32x4_t vld1q_s32(const int32_t *p) { int32x4_t r; memcpy(r.v, p, 16); return r; }
static inline float32x4_t vld1q_f32(const float *p) { float32x4_t r; memcpy(r.v, p, 16); return r; }
static inline void vst1q_s8(int8_t *p, int8x16_t a) { memcpy(p, a.v, 16); }
static inline void vst1q_f32(float *p, float32x4_t a) { memcpy(p, a.v, 16); }

static inline uint8x16_t vdupq_n_u8(uint8_t x) { uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = x; return r; }
static inline int32x4_t vdupq_n_s32(int32_t x) { int32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = x; return r; }
static inline float32x4_t vdupq_n_f32(float x) { float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = x; return r; }

static inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) { for (int i = 0; i < 16; i++) a.v[i] &= b.v[i]; return a; }
static inline uint8x16_t vshrq_n_u8(uint8x16_t a, int n) { for (int i = 0; i < 16; i++) a.v[i] >>= n; return a; }
static inline int8x16_t vqtbl1q_s8(int8x16_t t, uint8x16_t idx) { int8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = idx.v[i] < 16 ? t.v[idx.v[i]] : 0; return r; }

static inline int32x4_t vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc.v[i] += (int32_t)a.v[4 * i + j] * b.v[4 * i + j];
    return acc;
}
static inline int32x4_t vdotq_laneq_s32(int32x4_t acc, int8x16_t a, int8x16_t b, int lane) {
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc.v[i] += (int32_t)a.v[4 * i + j] * b.v[4 * lane + j];
    return acc;
}
static inline int32x4_t vaddq_s32(int32x4_t a, int32x4_t b) { for (int i = 0; i < 4; i++) a.v[i] += b.v[i]; return a; }
static inline int32x4_t vmlaq_s32(int32x4_t a, int32x4_t b, int32x4_t c) { for (int i = 0; i < 4; i++) a.v[i] += b.v[i] * c.v[i]; return a; }
static inline int32x4_t vmlaq_n_s32(int32x4_t a, int32x4_t b, int32_t c) { for (int i = 0; i < 4; i++) a.v[i] += b.v[i] * c; return a; }
static inline int32x4_t vpaddq_s32(int32x4_t a, int32x4_t b) { int32x4_t r = { { a.v[0] + a.v[1], a.v[2] + a.v[3], b.v[0] + b.v[1], b.v[2] + b.v[3] } }; return r; }
static inline int32_t vaddvq_s32(int32x4_t a) { return a.v[0] + a.v[1] + a.v[2] + a.v[3]; }

static inline float32x4_t vcvtq_f32_s32(int32x4_t a) { float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = (float)a.v[i]; return r; }
static inline float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { for (int i = 0; i < 4; i++) a.v[i] = fmaf(b.v[i], c.v[i], a.v[i]); return a; }
static inline float32x4_t vfmaq_n_f32(float32x4_t a, float32x4_t b, float c) { for (int i = 0; i < 4; i++) a.v[i] = fmaf(b.v[i], c, a.v[i]); return a; }
static inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; i++) a.v[i] *= b.v[i]; return a; }
static inline float32x4_t vmulq_n_f32(float32x4_t a, float b) { for (int i = 0; i < 4; i++) a.v[i] *= b; return a; }

// transposes: trn1 takes even elements (a0 b0 a2 b2), trn2 odd (a1 b1 a3 b3)
#define EMU_TRN(T, n, name1, name2) \
    static inline T name1(T a, T b) { T r; for (int i = 0; i < n; i += 2) { r.v[i] = a.v[i]; r.v[i + 1] = b.v[i]; } return r; } \
    static inline T name2(T a, T b) { T r; for (int i = 0; i < n; i += 2) { r.v[i] = a.v[i + 1]; r.v[i + 1] = b.v[i + 1]; } return r; }
EMU_TRN(int32x4_t, 4, vtrn1q_s32, vtrn2q_s32)
EMU_TRN(int64x2_t, 2, vtrn1q_s64, vtrn2q_s64)
EMU_TRN(float32x4_t, 4, vtrn1q_f32, vtrn2q_f32)
EMU_TRN(float64x2_t, 2, vtrn1q_f64, vtrn2q_f64)
