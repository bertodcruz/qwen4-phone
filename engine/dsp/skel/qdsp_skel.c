// Hand-written FastRPC skel for the cDSP unsigned PD (Hexagon v66, HVX 128B).
// No Hexagon SDK: the QAIC glue is replaced by a direct switch on the method
// index. Interface (remote_handle64 style):
//   method 0: open(uri)          in: [int32 len][char uri[len]]  out handle: h64
//   method 1: close(h)           in handle: h64
//   method 2: hello              in: int32 x            out: int32 r[8]
//   method 3: bench              in: uint32 p[16], data out: uint64 r[16]
//   method 4: power              in: uint32 p[16]       out: int32 r[16]
#include <stdint.h>
#include <stddef.h>

typedef int HVX_Vector __attribute__((__vector_size__(128))) __attribute__((aligned(128)));
typedef int HVX_VectorPair __attribute__((__vector_size__(256))) __attribute__((aligned(256)));
typedef int HVX_VectorPred __attribute__((__vector_size__(128))) __attribute__((aligned(128)));
typedef HVX_Vector HVX_UVector __attribute__((aligned(4)));
#include <hvx_hexagon_protos.h>

typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; remote_handle64 h64; } remote_arg;

#define SC_METHOD(sc) (((sc) >> 24) & 0x1f)
#define SC_IN(sc) (((sc) >> 16) & 0xff)
#define SC_OUT(sc) (((sc) >> 8) & 0xff)

// ---- imported from the fastrpc shell (resolved by the DSP dynamic loader) ----
extern uint64_t HAP_perf_get_time_us(void);
extern int qurt_hvx_lock(int mode);   // QURT_HVX_MODE_128B = 1
extern int qurt_hvx_unlock(void);
extern int HAP_power_set(void *ctx, void *req);

// ---- HAP_power request layouts (re-declared from memory of HAP_power.h) ----
typedef struct {
  unsigned char set_mips;
  unsigned int mipsPerThread;
  unsigned int mipsTotal;
  unsigned char set_bus_bw;
  uint64_t bwBytePerSec;
  unsigned short busbwUsagePercentage;
  unsigned char set_latency;
  int latency;
} hap_mips_bw;
typedef struct { unsigned int min_corner, max_corner, target_corner; } hap_corners;
typedef struct {
  unsigned char set_dcvs_enable;
  unsigned char dcvs_enable;
  unsigned int dcvs_option;
  unsigned char set_latency;
  unsigned int latency;
  unsigned char set_core_params;
  hap_corners core_params;
  unsigned char set_bus_params;
  hap_corners bus_params;
  unsigned char set_dcvs_v3_params;
  unsigned int reserved;
  unsigned char set_sleep_disable;
  unsigned char sleep_disable;
} hap_dcvs_v3;
typedef struct {
  int type;
  union {
    hap_mips_bw mips_bw;
    unsigned char hvx_power_up;
    int apptype;
    hap_dcvs_v3 dcvs_v3;
    unsigned char pad[128];
  };
} hap_power_req;

static int power_ctx;

static int do_power(const uint32_t *p, int32_t *r) {
  hap_power_req q;
  unsigned char *z = (unsigned char *)&q;
  for (unsigned i = 0; i < sizeof q; i++) z[i] = 0;
  int n = 0;
  // HVX power up (type 2)
  q.type = 2; q.hvx_power_up = 1;
  r[n++] = HAP_power_set(&power_ctx, &q);
  // apptype compute (type 3, class 1)
  for (unsigned i = 0; i < sizeof q; i++) z[i] = 0;
  q.type = 3; q.apptype = 1;
  r[n++] = HAP_power_set(&power_ctx, &q);
  if (p[0] & 1) {  // mips/bw vote (type 1)
    for (unsigned i = 0; i < sizeof q; i++) z[i] = 0;
    q.type = 1;
    q.mips_bw.set_mips = 1; q.mips_bw.mipsPerThread = 1000; q.mips_bw.mipsTotal = 4000;
    q.mips_bw.set_bus_bw = 1; q.mips_bw.bwBytePerSec = (uint64_t)p[1] * 1000000ull;
    q.mips_bw.busbwUsagePercentage = 100;
    q.mips_bw.set_latency = 1; q.mips_bw.latency = 10;
    r[n++] = HAP_power_set(&power_ctx, &q);
  } else r[n++] = -9999;
  if (p[0] & 2) {  // DCVS v3, all corners pinned (type 10)
    for (unsigned i = 0; i < sizeof q; i++) z[i] = 0;
    q.type = 10;
    q.dcvs_v3.set_dcvs_enable = 1; q.dcvs_v3.dcvs_enable = 0;
    q.dcvs_v3.set_core_params = 1;
    q.dcvs_v3.core_params.min_corner = p[2]; q.dcvs_v3.core_params.max_corner = p[2];
    q.dcvs_v3.core_params.target_corner = p[2];
    q.dcvs_v3.set_bus_params = 1;
    q.dcvs_v3.bus_params.min_corner = p[3]; q.dcvs_v3.bus_params.max_corner = p[3];
    q.dcvs_v3.bus_params.target_corner = p[3];
    q.dcvs_v3.set_sleep_disable = 1; q.dcvs_v3.sleep_disable = 1;
    r[n++] = HAP_power_set(&power_ctx, &q);
  } else r[n++] = -9999;
  return 0;
}

static inline uint64_t pcycles(void) {
  uint64_t c;
  __asm__ volatile("%0 = upcycle" : "=r"(c));
  return c;
}

static inline void l2fetch(const void *p, uint32_t desc) {
  __asm__ volatile("l2fetch(%0,%1)" : : "r"(p), "r"(desc) : "memory");
}
// desc: stride[31:16] width[15:8] height[7:0]; 128B rows, h rows
#define L2DESC(h) ((128u << 16) | (128u << 8) | (h))

static int8_t act[65536] __attribute__((aligned(128)));
static int8_t actT[65536] __attribute__((aligned(128)));
extern void *HAP_request_VTCM(unsigned int size, unsigned int single_page);
extern int HAP_release_VTCM(void *p);
extern int HAP_query_total_VTCM(unsigned int *page_size, unsigned int *page_count);

static inline int32_t hsum_w(HVX_Vector v) {
  for (int s = 64; s >= 4; s >>= 1) v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, s));
  return Q6_R_vextract_VR(v, 0);
}

// mode 0: plain HVX streaming read, xor/add into 4 accumulators
static int64_t k_read(const uint8_t *buf, size_t n, uint32_t pf) {
  const HVX_Vector *v = (const HVX_Vector *)buf;
  size_t nv = n / 128;
  HVX_Vector a0 = Q6_V_vzero(), a1 = a0, a2 = a0, a3 = a0;
  const uint32_t blk = 64;  // vectors per prefetch block (8 KB)
  for (size_t i = 0; i < nv; i += blk) {
    if (pf && i + pf * blk < nv) l2fetch(v + i + pf * blk, L2DESC(blk));
    size_t e = i + blk < nv ? i + blk : nv;
    for (size_t j = i; j + 4 <= e; j += 4) {
      a0 = Q6_Vw_vadd_VwVw(a0, v[j]);
      a1 = Q6_Vw_vadd_VwVw(a1, v[j + 1]);
      a2 = Q6_Vw_vadd_VwVw(a2, v[j + 2]);
      a3 = Q6_Vw_vadd_VwVw(a3, v[j + 3]);
    }
  }
  a0 = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(a0, a1), Q6_Vw_vadd_VwVw(a2, a3));
  return hsum_w(a0);
}

// mode 1: 4-bit weights. Row = K weights = K/2 bytes. Within each 128-byte
// vector, byte j holds w[j] (low nibble) and w[j+128] (high nibble).
// dot = sum_k w[k]*act[k]  (weights unsigned 0..15, act int8), int32 accum.
static int64_t k_q4(const uint8_t *buf, size_t n, uint32_t K, uint32_t pf) {
  const HVX_Vector *w = (const HVX_Vector *)buf;
  const HVX_Vector *a = (const HVX_Vector *)act;
  uint32_t vpr = K / 256;            // weight vectors per row
  size_t rows = n / (K / 2);
  const HVX_Vector m = Q6_Vb_vsplat_R(0x0f);
  int64_t total = 0;
  const uint8_t *pfp = buf;
  const uint8_t *end = buf + n;
  for (size_t r = 0; r < rows; r++) {
    const HVX_Vector *wr = w + (size_t)r * vpr;
    if (pf) {
      const uint8_t *t = (const uint8_t *)wr + (size_t)pf * 8192;
      while (pfp < t && pfp + 8192 <= end) { l2fetch(pfp, L2DESC(64)); pfp += 8192; }
    }
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = acc0;
    for (uint32_t j = 0; j < vpr; j++) {
      HVX_Vector x = wr[j];
      HVX_Vector lo = Q6_V_vand_VV(x, m);
      HVX_Vector hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 4), m);
      acc0 = Q6_Vw_vrmpyacc_VwVubVb(acc0, lo, a[2 * j]);
      acc1 = Q6_Vw_vrmpyacc_VwVubVb(acc1, hi, a[2 * j + 1]);
    }
    total += hsum_w(Q6_Vw_vadd_VwVw(acc0, acc1));
  }
  return total;
}

// mode 2: 2-bit weights. 128B vector holds 512 weights: plane p = (byte>>2p)&3
static int64_t k_q2(const uint8_t *buf, size_t n, uint32_t K, uint32_t pf) {
  const HVX_Vector *w = (const HVX_Vector *)buf;
  const HVX_Vector *a = (const HVX_Vector *)act;
  uint32_t vpr = K / 512;
  size_t rows = n / (K / 4);
  const HVX_Vector m = Q6_Vb_vsplat_R(0x03);
  int64_t total = 0;
  const uint8_t *pfp = buf;
  const uint8_t *end = buf + n;
  for (size_t r = 0; r < rows; r++) {
    const HVX_Vector *wr = w + (size_t)r * vpr;
    if (pf) {
      const uint8_t *t = (const uint8_t *)wr + (size_t)pf * 8192;
      while (pfp < t && pfp + 8192 <= end) { l2fetch(pfp, L2DESC(64)); pfp += 8192; }
    }
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = acc0;
    for (uint32_t j = 0; j < vpr; j++) {
      HVX_Vector x = wr[j];
      HVX_Vector p0 = Q6_V_vand_VV(x, m);
      HVX_Vector p1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 2), m);
      HVX_Vector p2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 4), m);
      HVX_Vector p3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 6), m);
      acc0 = Q6_Vw_vrmpyacc_VwVubVb(acc0, p0, a[4 * j]);
      acc1 = Q6_Vw_vrmpyacc_VwVubVb(acc1, p1, a[4 * j + 1]);
      acc0 = Q6_Vw_vrmpyacc_VwVubVb(acc0, p2, a[4 * j + 2]);
      acc1 = Q6_Vw_vrmpyacc_VwVubVb(acc1, p3, a[4 * j + 3]);
    }
    total += hsum_w(Q6_Vw_vadd_VwVw(acc0, acc1));
  }
  return total;
}


// ---- batched GEMM: weights x N int8 activation vectors ----
// Layout: 32-row blocks. Each 128B weight vector = 32 rows x 4 consecutive k
// (byte 4r+kk). int8: vector j covers k=4j..4j+3. q4: lo nibbles k=8j..8j+3,
// hi nibbles k=8j+4..8j+7. q2: plane p=(b>>2p)&3 covers k=16j+4p..+3.
// MAC: Vx.w += vrmpy(Vu.ub, Rt.b): activations broadcast from scalar regs,
// weights reused across all N from a register.
static inline __attribute__((always_inline)) int32_t
gemm_body(const uint8_t *buf, size_t n, uint32_t K, uint32_t pf, const int8_t *A,
          const int N, const int bits) {
  const HVX_Vector *w = (const HVX_Vector *)buf;
  size_t bpb = (size_t)K * 32 * bits / 8;
  size_t nblk = n / bpb, vpb = bpb / 128;
  HVX_Vector chk = Q6_V_vzero();
  const HVX_Vector m4 = Q6_Vb_vsplat_R(0x0f), m2 = Q6_Vb_vsplat_R(0x03);
  const uint8_t *pfp = buf, *end = buf + n;
  for (size_t b = 0; b < nblk; b++) {
    const HVX_Vector *wb = w + b * vpb;
    if (pf && b == 0)
      for (uint32_t q = 0; q < pf && pfp + 8192 <= end; q++) { l2fetch(pfp, L2DESC(64)); pfp += 8192; }
    HVX_Vector acc[N];
#pragma clang loop unroll(full)
    for (int i = 0; i < N; i++) acc[i] = Q6_V_vzero();
    for (size_t j = 0; j < vpb; j++) {
      if (pf && (j & 63) == 0) {
        const uint8_t *t = (const uint8_t *)(wb + j) + (size_t)pf * 8192;
        if (t + 8192 <= end) l2fetch(t, L2DESC(64));
      }
      HVX_Vector x = wb[j];
      if (bits == 8) {
#pragma clang loop unroll(full)
        for (int i = 0; i < N; i++)
          acc[i] = Q6_Vw_vrmpyacc_VwVubRb(acc[i], x, *(const int32_t *)(A + (j * N + i) * 4));
      } else if (bits == 4) {
        HVX_Vector lo = Q6_V_vand_VV(x, m4);
        HVX_Vector hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 4), m4);
#pragma clang loop unroll(full)
        for (int i = 0; i < N; i++) {
          uint64_t a = *(const uint64_t *)(A + (j * N + i) * 8);
          acc[i] = Q6_Vw_vrmpyacc_VwVubRb(acc[i], lo, (int32_t)a);
          acc[i] = Q6_Vw_vrmpyacc_VwVubRb(acc[i], hi, (int32_t)(a >> 32));
        }
      } else {
        HVX_Vector p0 = Q6_V_vand_VV(x, m2);
        HVX_Vector p1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 2), m2);
        HVX_Vector p2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 4), m2);
        HVX_Vector p3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 6), m2);
#pragma clang loop unroll(full)
        for (int i = 0; i < N; i++) {
          uint64_t a = *(const uint64_t *)(A + (j * N + i) * 16);
          uint64_t c = *(const uint64_t *)(A + (j * N + i) * 16 + 8);
          acc[i] = Q6_Vw_vrmpyacc_VwVubRb(acc[i], p0, (int32_t)a);
          acc[i] = Q6_Vw_vrmpyacc_VwVubRb(acc[i], p1, (int32_t)(a >> 32));
          acc[i] = Q6_Vw_vrmpyacc_VwVubRb(acc[i], p2, (int32_t)c);
          acc[i] = Q6_Vw_vrmpyacc_VwVubRb(acc[i], p3, (int32_t)(c >> 32));
        }
      }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < N; i++) chk = Q6_Vw_vadd_VwVw(chk, acc[i]);
  }
  return hsum_w(chk);
}
#define GF(B, NN) static __attribute__((noinline)) int32_t g_##B##_##NN(const uint8_t *b, size_t n, uint32_t K, uint32_t pf, const int8_t *A) { return gemm_body(b, n, K, pf, A, NN, B); }
GF(8,1) GF(8,4) GF(8,8) GF(8,16) GF(4,1) GF(4,4) GF(4,8) GF(4,16) GF(2,1) GF(2,4) GF(2,8) GF(2,16)
static int32_t gemm(int bits, int N, const uint8_t *b, size_t n, uint32_t K, uint32_t pf, const int8_t *A) {
#define C(B) if (bits == B) { if (N == 1) return g_##B##_1(b,n,K,pf,A); if (N == 4) return g_##B##_4(b,n,K,pf,A); \
  if (N == 8) return g_##B##_8(b,n,K,pf,A); if (N == 16) return g_##B##_16(b,n,K,pf,A); }
  C(8) C(4) C(2)
  return 0x7fffffff;
}
static int32_t gemm_ref(int bits, int N, const uint8_t *buf, size_t n, uint32_t K, const int8_t *A) {
  size_t bpb = (size_t)K * 32 * bits / 8, nblk = n / bpb;
  uint32_t total = 0;
  for (size_t b = 0; b < nblk; b++)
    for (int r = 0; r < 32; r++)
      for (uint32_t k = 0; k < K; k++) {
        int w;
        const uint8_t *v;
        if (bits == 8) { v = buf + b * bpb + (k / 4) * 128; w = v[4 * r + k % 4]; }
        else if (bits == 4) { v = buf + b * bpb + (k / 8) * 128; uint8_t x = v[4 * r + k % 4]; w = (k % 8) < 4 ? (x & 15) : (x >> 4); }
        else { v = buf + b * bpb + (k / 16) * 128; uint8_t x = v[4 * r + k % 4]; w = (x >> (2 * ((k % 16) / 4))) & 3; }
        for (int i = 0; i < N; i++) total += (uint32_t)(w * A[i * K + k]);
      }
  return (int32_t)total;
}

// scalar reference for verification (small sizes)
static int64_t ref_q(const uint8_t *buf, size_t n, uint32_t K, int bits) {
  int64_t total = 0;
  if (bits == 4) {
    size_t rb = K / 2;
    for (size_t r = 0; r < n / rb; r++)
      for (uint32_t k = 0; k < K; k++) {
        uint32_t blk = k / 256, o = k % 256;
        uint8_t b = buf[r * rb + blk * 128 + (o & 127)];
        int w = o < 128 ? (b & 15) : (b >> 4);
        total += w * act[k];
      }
  } else {
    size_t rb = K / 4;
    for (size_t r = 0; r < n / rb; r++)
      for (uint32_t k = 0; k < K; k++) {
        uint32_t blk = k / 512, o = k % 512;
        uint8_t b = buf[r * rb + blk * 128 + (o & 127)];
        int w = (b >> (2 * (o / 128))) & 3;
        total += w * act[k];
      }
  }
  return total;
}

static int do_bench(const uint32_t *p, const uint8_t *data, size_t dlen, uint64_t *r) {
  uint32_t mode = p[0], iters = p[1], K = p[2], pf = p[3], lockhvx = p[4];
  for (uint32_t i = 0; i < K && i < sizeof act; i++) act[i] = (int8_t)((i * 37 + 11) & 0xff);
  uint32_t Nb = p[5] ? p[5] : 1, usevtcm = p[6];
  const int8_t *A = act;
  void *vt = 0;
  for (uint32_t i = 0; i < Nb * K && i < sizeof act; i++) act[i] = (int8_t)((i * 37 + 11) & 0xff);
  {  // interleaved copy for the GEMM kernels: [k/g][n][g], g = 4/8/16 for int8/q4/q2
    uint32_t g = (mode == 10) ? 4 : (mode == 11) ? 8 : 16;
    for (uint32_t i = 0; i < Nb && (i + 1) * K <= sizeof act; i++)
      for (uint32_t k = 0; k < K; k++) actT[(k / g) * Nb * g + i * g + k % g] = act[i * K + k];
    if (mode >= 10 && mode <= 12) A = actT;
  }
  if (usevtcm) {
    unsigned ps = 0, pc = 0;
    r[7] = (uint64_t)(int64_t)HAP_query_total_VTCM(&ps, &pc);
    r[8] = ((uint64_t)ps << 32) | pc;
    vt = HAP_request_VTCM(usevtcm, 1);
    r[6] = (uint64_t)(uintptr_t)vt;
    if (!vt) return 0;
    int8_t *d = (int8_t *)vt;
    for (uint32_t i = 0; i < Nb * K && i < usevtcm; i++) d[i] = A[i];
    A = d;
  }
  int lk = lockhvx ? qurt_hvx_lock(1) : 0;
  r[0] = (uint64_t)(int64_t)lk;
  if (lk != 0) return 0;
  size_t n = dlen & ~(size_t)(128 - 1);
  int64_t cs = 0;
  uint64_t t0 = HAP_perf_get_time_us(), c0 = pcycles();
  for (uint32_t it = 0; it < iters; it++) {
    if (mode == 0) cs += k_read(data, n, pf);
    else if (mode == 1) cs += k_q4(data, n, K, pf);
    else if (mode == 2) cs += k_q2(data, n, K, pf);
    else if (mode == 5) cs += ref_q(data, n, K, 4);
    else if (mode == 6) cs += ref_q(data, n, K, 2);
    else if (mode >= 10 && mode <= 12) cs += gemm(mode == 10 ? 8 : mode == 11 ? 4 : 2, Nb, data, n, K, pf, A);
    else if (mode >= 20 && mode <= 22) cs += gemm_ref(mode == 20 ? 8 : mode == 21 ? 4 : 2, Nb, data, n, K, A);
  }
  uint64_t c1 = pcycles(), t1 = HAP_perf_get_time_us();
  if (lockhvx) qurt_hvx_unlock();
  if (vt) HAP_release_VTCM(vt);
  r[1] = t1 - t0;
  r[2] = c1 - c0;
  r[3] = (uint64_t)cs;
  r[4] = n;
  r[5] = (uint64_t)(uintptr_t)data;
  return 0;
}

// ---- persistent worker: polling shared-buffer job queue (no FastRPC call per job) ----
// ctl (first 256 B of the ctl buffer, cached on both sides, explicit cache ops):
//   line 0 (CPU writes): u32 seq, u32 op, u32 a[30]      line 1 (DSP writes): u32 done, u32 status, u32 r[30]
// op 0: nop; op 0xdead: quit. Jobs read/write the data arena (pra[1]) by offset.
static inline void dc_inva(const volatile void *p) { __asm__ volatile("dcinva(%0)" : : "r"(p) : "memory"); }
static inline void dc_clean(const volatile void *p) { __asm__ volatile("dccleana(%0)" : : "r"(p) : "memory"); }
static inline void dsp_barrier(void) { __asm__ volatile("barrier" : : : "memory"); }
typedef int (*job_fn)(const volatile uint32_t *in, volatile uint32_t *out, uint8_t *arena, size_t alen);
// ---- op 1: Q4S matmul (nord dense format, repacked for HVX at load; same quantized values as the CPU path) ----
// weights per (32-row group, 256-block), 4480 B: f32 d[32] | u8 scU[8 chunks][32 rows] (= sc + 128) |
//   32 x 128 B code vectors, vector j (k = 8j..8j+7): byte 4r+kk lo nibble k=8j+kk, hi nibble k=8j+4+kk, nibble = w + 8
// activations (Q8K): xq int8 [N][K], xd f32 [N][K/256], xs int32 [N][K/32] = 8 * sum(x over the 32-chunk)
// y[n*ldy + r] = scale * sum_b d[r,b] * xd[n,b] * sum_ch sc[r,b,ch] * sum_k w x
static inline void inva_range(const void *p, size_t n) {
  const uint8_t *a = (const uint8_t *)((uintptr_t)p & ~31u), *e = (const uint8_t *)p + n;
  for (; a < e; a += 32) dc_inva(a);
}
static inline void clean_range(const void *p, size_t n) {
  const uint8_t *a = (const uint8_t *)((uintptr_t)p & ~31u), *e = (const uint8_t *)p + n;
  for (; a < e; a += 32) dc_clean(a);
}
// v2 layout per (32-row group, 256-block), 4480 B: f32 d[32] | sc 2 x 128 B | 32 x 128 B codes
//   sc vector h (chunks 4h..4h+3): byte 2i = sc[4h][i], 2i+1 = sc[4h+1][i], 64+2i = sc[4h+2][i], 64+2i+1 = sc[4h+3][i]
//   (int8; vunpack to halfwords puts chunk 4h / 4h+2 in the even halfword of word i, 4h+1 / 4h+3 in the odd one)
// Output: exact int32 block sums T[rg][b][n][32] = sum_ch sc * sum_k w * x (w = nibble - 8); the CPU applies the f32 scales.
#define Q4S_HVX(NT)                                                                                              \
static void q4s_hvx_##NT(const uint8_t *g0, int nb, int K, const int8_t *xq, const int32_t *xs, int32_t *T,      \
                         int Nall, int pf) {                                                                     \
  const HVX_Vector m4 = Q6_Vb_vsplat_R(0x0f);                                                                    \
  for (int b = 0; b < nb; b++) {                                                                                 \
    const uint8_t *g = g0 + (size_t)b * 4480;                                                                    \
    l2fetch(g + (size_t)pf * 4480, L2DESC(35));                                                                  \
    const HVX_Vector *sv = (const HVX_Vector *)(g + 128);                                                        \
    const HVX_Vector *cv = (const HVX_Vector *)(g + 384);                                                        \
    HVX_Vector acc[NT];                                                                                          \
    for (int n = 0; n < NT; n++) acc[n] = Q6_V_vzero();                                                          \
    for (int h = 0; h < 2; h++) {                                                                                \
      HVX_VectorPair sp = Q6_Wh_vunpack_Vb(sv[h]);                                                               \
      for (int q = 0; q < 4; q++) {                                                                              \
        int ch = 4 * h + q;                                                                                      \
        HVX_Vector s2 = (q < 2) ? Q6_V_lo_W(sp) : Q6_V_hi_W(sp);                                                 \
        HVX_Vector scv = (q & 1) ? Q6_Vw_vasr_VwR(s2, 16) : s2;                                                  \
        HVX_Vector lo[4], hi[4];                                                                                 \
        for (int v = 0; v < 4; v++) {                                                                            \
          HVX_Vector x = cv[ch * 4 + v];                                                                         \
          lo[v] = Q6_V_vand_VV(x, m4); hi[v] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 4), m4);                         \
        }                                                                                                        \
        for (int n = 0; n < NT; n++) {                                                                           \
          const int8_t *p = xq + (size_t)n * K + 256 * b + 32 * ch;                                              \
          HVX_Vector t = Q6_V_vsplat_R(-xs[(size_t)n * (K / 32) + b * 8 + ch]);                                  \
          for (int v = 0; v < 4; v++) {                                                                          \
            uint64_t a = *(const uint64_t *)(p + 8 * v);                                                         \
            t = Q6_Vw_vrmpyacc_VwVubRb(t, lo[v], (int32_t)a);                                                    \
            t = Q6_Vw_vrmpyacc_VwVubRb(t, hi[v], (int32_t)(a >> 32));                                            \
          }                                                                                                      \
          acc[n] = Q6_Vw_vmpyieacc_VwVwVh(acc[n], t, scv);                                                       \
        }                                                                                                        \
      }                                                                                                          \
    }                                                                                                            \
    for (int n = 0; n < NT; n++) ((HVX_Vector *)T)[b * Nall + n] = acc[n];                                       \
  }                                                                                                              \
}
Q4S_HVX(1) Q4S_HVX(2) Q4S_HVX(3) Q4S_HVX(4)
// 2-bit probe layout per (32-row group, 256-block), 2432 B: f32 d'[32] | sc 2 x 128 B (as v2) | 16 x 128 B codes
//   code vector v (k = 16v..16v+15): byte 4r+kk, bits 2p..2p+1 = u at k = 16v + 4p + kk (u = 0..3)
#define Q2_HVX(NT)                                                                                               \
static void q2_hvx_##NT(const uint8_t *g0, int nb, int K, const int8_t *xq, const int32_t *xs, int32_t *T,       \
                        int Nall, int pf) {                                                                      \
  const HVX_Vector m2 = Q6_Vb_vsplat_R(0x03);                                                                    \
  for (int b = 0; b < nb; b++) {                                                                                 \
    const uint8_t *g = g0 + (size_t)b * 2432;                                                                    \
    l2fetch(g + (size_t)pf * 2432, L2DESC(19));                                                                  \
    const HVX_Vector *sv = (const HVX_Vector *)(g + 128);                                                        \
    const HVX_Vector *cv = (const HVX_Vector *)(g + 384);                                                        \
    HVX_Vector acc[NT];                                                                                          \
    for (int n = 0; n < NT; n++) acc[n] = Q6_V_vzero();                                                          \
    for (int h = 0; h < 2; h++) {                                                                                \
      HVX_VectorPair sp = Q6_Wh_vunpack_Vb(sv[h]);                                                               \
      for (int q = 0; q < 4; q++) {                                                                              \
        int ch = 4 * h + q;                                                                                      \
        HVX_Vector s2 = (q < 2) ? Q6_V_lo_W(sp) : Q6_V_hi_W(sp);                                                 \
        HVX_Vector scv = (q & 1) ? Q6_Vw_vasr_VwR(s2, 16) : s2;                                                  \
        HVX_Vector pl[2][4];                                                                                     \
        for (int v = 0; v < 2; v++) {                                                                            \
          HVX_Vector x = cv[ch * 2 + v];                                                                         \
          pl[v][0] = Q6_V_vand_VV(x, m2);                                                                        \
          pl[v][1] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 2), m2);                                                   \
          pl[v][2] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 4), m2);                                                   \
          pl[v][3] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(x, 6), m2);                                                   \
        }                                                                                                        \
        for (int n = 0; n < NT; n++) {                                                                           \
          const int8_t *p = xq + (size_t)n * K + 256 * b + 32 * ch;                                              \
          HVX_Vector t = Q6_V_vsplat_R(-xs[(size_t)n * (K / 32) + b * 8 + ch]);                                  \
          for (int v = 0; v < 2; v++) {                                                                          \
            uint64_t a0 = *(const uint64_t *)(p + 16 * v), a1 = *(const uint64_t *)(p + 16 * v + 8);             \
            t = Q6_Vw_vrmpyacc_VwVubRb(t, pl[v][0], (int32_t)a0);                                                \
            t = Q6_Vw_vrmpyacc_VwVubRb(t, pl[v][1], (int32_t)(a0 >> 32));                                        \
            t = Q6_Vw_vrmpyacc_VwVubRb(t, pl[v][2], (int32_t)a1);                                                \
            t = Q6_Vw_vrmpyacc_VwVubRb(t, pl[v][3], (int32_t)(a1 >> 32));                                        \
          }                                                                                                      \
          acc[n] = Q6_Vw_vmpyieacc_VwVwVh(acc[n], t, scv);                                                       \
        }                                                                                                        \
      }                                                                                                          \
    }                                                                                                            \
    for (int n = 0; n < NT; n++) ((HVX_Vector *)T)[b * Nall + n] = acc[n];                                       \
  }                                                                                                              \
}
Q2_HVX(1) Q2_HVX(2) Q2_HVX(3) Q2_HVX(4)
// args: a[0] w_off a[1] M a[2] K a[3] N a[4] x_off a[5] (unused) a[6] xs_off a[7] T_off a[8] seq a[9] (unused)
//       a[10] rg0 a[11] rg1 (32-row groups) a[12] prefetch distance (blocks) a[13] worker
// progress: o[1] = (seq & 0xffff) << 16 | row groups done (cleaned to memory after each row group)
static int job_q4s(const volatile uint32_t *a, volatile uint32_t *o, uint8_t *arena, size_t alen) {
  (void)alen;
  uint32_t K = a[2], N = a[3], seq = a[8], rg0 = a[10], rg1 = a[11];
  int nb = K / 256, pf = a[12] ? (int)a[12] : 3;
  const int8_t *xq = (const int8_t *)(arena + a[4]);
  const int32_t *xs = (const int32_t *)(arena + a[6]); int32_t *T = (int32_t *)(arena + a[7]);
  inva_range(xq, (size_t)N * K); inva_range(xs, (size_t)N * (K / 32) * 4);
  uint64_t t0 = HAP_perf_get_time_us();
  const uint8_t *W = arena + a[0];
  for (uint32_t rg = rg0; rg < rg1; rg++) {
    const uint8_t *g0 = W + (size_t)rg * nb * 4480; int32_t *Tr = T + (size_t)rg * nb * N * 32;
    for (uint32_t n0 = 0; n0 < N; n0 += 4) {   // 4-token tiles; the second tile reads this row group's weights from L2
      int nt = N - n0 < 4 ? N - n0 : 4;
      const int8_t *q = xq + (size_t)n0 * K; const int32_t *ss = xs + (size_t)n0 * (K / 32); int32_t *Tn = Tr + n0 * 32;
      switch (nt) {
        case 1: q4s_hvx_1(g0, nb, K, q, ss, Tn, N, pf); break;
        case 2: q4s_hvx_2(g0, nb, K, q, ss, Tn, N, pf); break;
        case 3: q4s_hvx_3(g0, nb, K, q, ss, Tn, N, pf); break;
        default: q4s_hvx_4(g0, nb, K, q, ss, Tn, N, pf);
      }
    }
    clean_range(Tr, (size_t)nb * N * 128);
    dsp_barrier();
    o[1] = (seq & 0xffff) << 16 | (rg + 1 - rg0);
    dc_clean(o);
    dsp_barrier();
  }
  o[0] = (uint32_t)(HAP_perf_get_time_us() - t0);
  return 0;
}
static int job_q2(const volatile uint32_t *a, volatile uint32_t *o, uint8_t *arena, size_t alen) {
  (void)alen;
  uint32_t K = a[2], N = a[3], seq = a[8], rg0 = a[10], rg1 = a[11];
  int nb = K / 256, pf = a[12] ? (int)a[12] : 3;
  const int8_t *xq = (const int8_t *)(arena + a[4]);
  const int32_t *xs = (const int32_t *)(arena + a[6]); int32_t *T = (int32_t *)(arena + a[7]);
  inva_range(xq, (size_t)N * K); inva_range(xs, (size_t)N * (K / 32) * 4);
  uint64_t t0 = HAP_perf_get_time_us();
  const uint8_t *W = arena + a[0];
  for (uint32_t rg = rg0; rg < rg1; rg++) {
    const uint8_t *g0 = W + (size_t)rg * nb * 2432; int32_t *Tr = T + (size_t)rg * nb * N * 32;
    for (uint32_t n0 = 0; n0 < N; n0 += 4) {   // 4-token tiles; the second tile reads this row group's weights from L2
      int nt = N - n0 < 4 ? N - n0 : 4;
      const int8_t *q = xq + (size_t)n0 * K; const int32_t *ss = xs + (size_t)n0 * (K / 32); int32_t *Tn = Tr + n0 * 32;
      switch (nt) {
        case 1: q2_hvx_1(g0, nb, K, q, ss, Tn, N, pf); break;
        case 2: q2_hvx_2(g0, nb, K, q, ss, Tn, N, pf); break;
        case 3: q2_hvx_3(g0, nb, K, q, ss, Tn, N, pf); break;
        default: q2_hvx_4(g0, nb, K, q, ss, Tn, N, pf);
      }
    }
    clean_range(Tr, (size_t)nb * N * 128);
    dsp_barrier();
    o[1] = (seq & 0xffff) << 16 | (rg + 1 - rg0);
    dc_clean(o);
    dsp_barrier();
  }
  o[0] = (uint32_t)(HAP_perf_get_time_us() - t0);
  return 0;
}
static job_fn serve_jobs[16] = { 0, job_q4s, job_q2 };
static int do_serve(volatile uint32_t *ctl, uint8_t *arena, size_t alen, uint64_t *r) {
  uint64_t njobs = 0, spins = 0, t0 = HAP_perf_get_time_us(), tl = t0;
  dc_inva(ctl); dc_inva(ctl + 32);
  uint32_t last = ctl[32], idle_us = ctl[64] ? ctl[64] : 1000000, pause_poll = ctl[65];   // start from the last finished job; exit after idle_us without work
  int lk = qurt_hvx_lock(1);
  for (;;) {
    dc_inva(ctl);
    uint32_t s = ctl[0];
    if (s == last) {
      if ((++spins & 255) == 0 && HAP_perf_get_time_us() - tl > idle_us) break;
      if (pause_poll) __asm__ volatile("pause(#255)");
      continue;
    }
    for (int i = 8; i < 32; i += 8) dc_inva(ctl + i);
    dsp_barrier();
    uint32_t op = ctl[1];
    if (op == 0xdead) break;
    int st = 0;
    if (op && op < 16 && serve_jobs[op]) st = serve_jobs[op](ctl + 2, ctl + 34, arena, alen);
    ctl[33] = (uint32_t)st;
    for (int i = 40; i < 64; i += 8) dc_clean(ctl + i);
    dsp_barrier();
    ctl[32] = s;
    dc_clean(ctl + 32);
    dsp_barrier();
    last = s; njobs++; tl = HAP_perf_get_time_us();
  }
  if (lk == 0) qurt_hvx_unlock();
  r[0] = njobs; r[1] = spins; r[2] = HAP_perf_get_time_us() - t0; r[3] = (uint64_t)(int64_t)lk;
  return 0;
}

int qdsp_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *pra) {
  (void)h;
  switch (SC_METHOD(sc)) {
    case 0:  // open: return a non-zero handle
      pra[2].h64 = 0x51d5;
      return 0;
    case 1:
      return 0;
    case 2: {
      if (SC_IN(sc) != 1 || SC_OUT(sc) != 1) return 0x2a;
      int32_t x = *(int32_t *)pra[0].buf.pv;
      int32_t *o = (int32_t *)pra[1].buf.pv;
      o[0] = x * 2 + 1;
      o[1] = 0x66;
      uint64_t t = HAP_perf_get_time_us();
      o[2] = (int32_t)t;
      o[3] = (int32_t)(t >> 32);
      uint64_t c = pcycles();
      o[4] = (int32_t)c;
      o[5] = (int32_t)(c >> 32);
      return 0;
    }
    case 3:
      if (SC_IN(sc) != 2 || SC_OUT(sc) != 1) return 0x2a;
      return do_bench((const uint32_t *)pra[0].buf.pv, (const uint8_t *)pra[1].buf.pv,
                      pra[1].buf.nLen, (uint64_t *)pra[2].buf.pv);
    case 4:
      if (SC_IN(sc) != 1 || SC_OUT(sc) != 1) return 0x2a;
      return do_power((const uint32_t *)pra[0].buf.pv, (int32_t *)pra[1].buf.pv);
    case 5:  // serve(ctl, arena) -> r[16]
      if (SC_IN(sc) != 2 || SC_OUT(sc) != 1) return 0x2a;
      return do_serve((volatile uint32_t *)pra[0].buf.pv, (uint8_t *)pra[1].buf.pv, pra[1].buf.nLen,
                      (uint64_t *)pra[2].buf.pv);
  }
  return 0x2b;
}
