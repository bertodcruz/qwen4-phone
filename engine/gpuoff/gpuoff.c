// gpuoff: see gpuoff.h
#define _GNU_SOURCE
#include "gpuoff.h"
#include "clload.h"
#include "gpuoff_cl.h"
#include <CL/cl_ext.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifndef CL_CONTEXT_PRIORITY_HINT_QCOM
#define CL_CONTEXT_PRIORITY_HINT_QCOM 0x40C9
#define CL_PRIORITY_HINT_HIGH_QCOM 0x40CA
#endif

static float fp16_f32(uint16_t h) { __fp16 f; memcpy(&f, &h, 2); return (float)f; }
static uint16_t f32_fp16(float x) { __fp16 f = (__fp16)x; uint16_t h; memcpy(&h, &f, 2); return h; }
static double gnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ------------------------------------------------------------------ ION regions (IO-coherent, CPU cached)
struct ion_allocation_data { uint64_t len; uint32_t heap_id_mask; uint32_t flags; uint32_t fd; uint32_t unused; };
#define ION_IOC_ALLOC _IOWR('I', 0, struct ion_allocation_data)
enum { ION_SYSTEM_HEAP = 25, ION_FLAG_CACHED = 1, MAXREG = 4096 };
typedef struct { uint8_t *p; size_t n; cl_mem m; int fd; } Region;
static Region reg[MAXREG]; static int nreg; static int ionfd = -1;
static pthread_mutex_t reg_mu = PTHREAD_MUTEX_INITIALIZER;

static cl_context ctx; static cl_device_id dev; static cl_command_queue q; static int ready;

static const Region *find_region(const void *p) {
    const uint8_t *b = p;
    for (int i = nreg - 1; i >= 0; i--) if (b >= reg[i].p && b < reg[i].p + reg[i].n) return &reg[i];
    return NULL;
}
int gpu_owns(const void *p) { return find_region(p) != NULL; }

// clean CPU cache lines to memory (for non-coherent imports written by the CPU)
static void clean_range(const void *p, size_t n) {
    for (uintptr_t a = (uintptr_t)p & ~(uintptr_t)63; a < (uintptr_t)p + n; a += 64) __asm__ volatile("dc cvac, %0" ::"r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}
static Region *new_region_pol(size_t bytes, int coherent);
static Region *new_region(size_t bytes) { return new_region_pol(bytes, 1); }
// GPU-private weights in KGSL's own allocation (ALLOC_HOST_PTR); filled through a map/unmap once
static cl_mem kgsl_buffer(size_t bytes, void (*fill)(void *, void *), void *arg) {
    cl_int e; cl_mem m = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, bytes, NULL, &e); if (e) return NULL;
    void *h = p_clEnqueueMapBuffer(q, m, CL_TRUE, CL_MAP_WRITE, 0, bytes, 0, NULL, NULL, &e); if (e) return NULL;
    fill(h, arg); p_clEnqueueUnmapMemObject(q, m, h, 0, NULL, NULL); p_clFinish(q); return m;
}
typedef struct { const void *p; size_t n; } Src; static void fill_copy(void *dst, void *src) { Src *r = src; memcpy(dst, r->p, r->n); }
static Region *new_region_pol(size_t bytes, int coherent) {
    size_t n = (bytes + 4095) & ~(size_t)4095;
    struct ion_allocation_data ad = { n, 1u << ION_SYSTEM_HEAP, ION_FLAG_CACHED, 0, 0 };
    if (ioctl(ionfd, ION_IOC_ALLOC, &ad)) { perror("gpuoff: ion alloc"); return NULL; }
    void *h = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, ad.fd, 0);
    if (h == MAP_FAILED) { perror("gpuoff: ion mmap"); close(ad.fd); return NULL; }
    cl_mem_ion_host_ptr ih; memset(&ih, 0, sizeof ih);
    ih.ext_host_ptr.allocation_type = CL_MEM_ION_HOST_PTR_QCOM; ih.ext_host_ptr.host_cache_policy = coherent ? CL_MEM_HOST_IOCOHERENT_QCOM : CL_MEM_HOST_WRITEBACK_QCOM;
    ih.ion_filedesc = ad.fd; ih.ion_hostptr = h;
    cl_int e; cl_mem m = p_clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM, n, &ih, &e);
    if (e) { fprintf(stderr, "gpuoff: ion import failed (%d)\n", e); munmap(h, n); close(ad.fd); return NULL; }
    pthread_mutex_lock(&reg_mu);
    if (nreg >= MAXREG) { pthread_mutex_unlock(&reg_mu); fprintf(stderr, "gpuoff: too many regions\n"); return NULL; }
    Region *r = &reg[nreg]; r->p = h; r->n = n; r->m = m; r->fd = ad.fd; nreg++;
    pthread_mutex_unlock(&reg_mu);
    return r;
}
static void drop_region(Region *r) {   // only the newest regions are dropped here (temporaries)
    pthread_mutex_lock(&reg_mu); p_clReleaseMemObject(r->m); munmap(r->p, r->n); close(r->fd); r->p = NULL; r->n = 0; pthread_mutex_unlock(&reg_mu);
}
void *gpu_alloc(size_t bytes) { Region *r = ready ? new_region(bytes) : NULL; return r ? r->p : NULL; }

// ------------------------------------------------------------------ kernels
// variants: FMT in {8,4} x NT in {1,2,4,8,16} x {rk, sk with SK in {4,8,16,32,64,128}}; built on first use
static const int NTS[5] = { 1, 2, 4, 8, 16 }; static const int SKS[6] = { 4, 8, 16, 32, 64, 128 };
static cl_kernel k_rk[2][5], k_sk[2][5][6], k_done;
static int force_nt, force_sk, force_r;
void gpu_force_kernel(int nt, int sk) { force_nt = nt; force_sk = sk; force_r = getenv("GPUOFF_R") ? atoi(getenv("GPUOFF_R")) : 0; }
static int nt_idx(int nt) { for (int i = 0; i < 5; i++) if (NTS[i] == nt) return i; return 3; }
static int sk_idx(int sk) { for (int i = 0; i < 6; i++) if (SKS[i] == sk) return i; return 2; }
static int wgs_for(int nt) { return nt >= 16 ? 64 : 128; }   // local memory: NT*WGS*16 B <= 32 KB

static cl_program build(const char *opts) {
    cl_int e; cl_program p = p_clCreateProgramWithSource(ctx, 1, &GPUOFF_CL, NULL, &e); CK(e);
    e = p_clBuildProgram(p, 1, &dev, opts, NULL, NULL);
    if (e) { static char log[1 << 15]; p_clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); fprintf(stderr, "gpuoff build(%s): %s\n", opts, log); return NULL; }
    return p;
}
static cl_kernel get_kernel(int f, int i, int sk) {
    cl_kernel *k = sk ? &k_sk[f][i][sk_idx(sk)] : &k_rk[f][i];
    if (!*k) { char o[192]; snprintf(o, sizeof o, "%s -DFMT=%d -DNT=%d -DWGS=%d -DSK=%d", getenv("GPUOFF_CLOPT") ? getenv("GPUOFF_CLOPT") : "",
                                     f ? 4 : 8, NTS[i], wgs_for(NTS[i]), sk ? sk : 16);
        cl_program p = build(o); if (!p) exit(1); cl_int e; *k = p_clCreateKernel(p, sk ? "g_sk" : "g_rk", &e); CK(e); }
    return *k;
}


// Code-generated c-major kernel with scalar registers only (private arrays spill to memory on Adreno: 4x slower).
static char *gen_cm(int R, int G, int KS) {
    size_t cap = 1 << 16; char *s = malloc(cap); int n = 0;
#define E(...) n += snprintf(s + n, cap - n, __VA_ARGS__)
    E("#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n");
    E("__kernel __attribute__((reqd_work_group_size(128,1,1)))\n"
      "void g_cm(__global const uint4* restrict WC, __global const uint* restrict DB, __global const uint4* restrict X4, __global const float* restrict XD,\n"
      " __global float* restrict Y, __global const int* restrict XO, int Mp, int rbase, int nrows, int nb, int N, int ldy, int yoff, int rstride, int yrstride, float scale) {\n");
    E(" const int RL = %d, lid = get_local_id(0), rl = lid %% RL, ks = lid / RL;\n", 128 / KS);
    E(" const int MR = nrows / %d, tr = get_group_id(0) * RL + rl, trc = min(tr, MR - 1);\n", R);
    E(" const int n0 = get_global_id(1) * %d, rep = get_global_id(2), row0 = rbase + rep * rstride + trc;\n", G);
    for (int g = 0; g < G; g++) E(" const int nn%d = min(n0 + %d, N - 1), xb%d = XO[nn%d] / 16, xd%d = XO[16 + nn%d];\n", g, g, g, g, g, g);
    for (int j = 0; j < R; j++) for (int g = 0; g < G; g++) E(" float f%d_%d = 0.f; int a%d_%d = 0;\n", j, g, j, g);
    E(" const int b0 = ks * nb / %d, b1 = (ks + 1) * nb / %d;\n", KS, KS);
    // 16 k per iteration (one uint4 of x per token live), int accumulators flushed to float once per 32-k block
    E(" for (int c = 2 * b0; c < 2 * b1; c++) {\n");
    for (int g = 0; g < G; g++) E("  const uint4 x%d = X4[xb%d + c];\n", g, g);
    for (int j = 0; j < R; j++) {
        E("  { const uint4 w = WC[c * Mp + row0 + %d * MR];\n", j);
        for (int g = 0; g < G; g++) E("    a%d_%d = qcom_dot8_acc(w.x, x%d.x, a%d_%d); a%d_%d = qcom_dot8_acc(w.y, x%d.y, a%d_%d); a%d_%d = qcom_dot8_acc(w.z, x%d.z, a%d_%d); a%d_%d = qcom_dot8_acc(w.w, x%d.w, a%d_%d);\n",
                                      j, g, g, j, g, j, g, g, j, g, j, g, g, j, g, j, g, g, j, g);
        E("  }\n");
    }
    E("  if (c & 1) { const int b = c >> 1;\n");
    for (int g = 0; g < G; g++) E("   const float xs%d = XD[xd%d + b];\n", g, g);
    for (int j = 0; j < R; j++) {
        E("   { const uint db = DB[b * Mp + row0 + %d * MR]; const float d = convert_float(as_half2(db).x); const int c0 = -128 * (int)(short)(db >> 16);\n", j);
        for (int g = 0; g < G; g++) E("     f%d_%d = mad((float)(a%d_%d + c0), d * xs%d, f%d_%d); a%d_%d = 0;\n", j, g, j, g, g, j, g, j, g);
        E("   }\n");
    }
    E("  }\n");
    E(" }\n Y += yoff + rep * yrstride;\n");
    if (KS == 1) {
        E(" if (tr < MR) {\n");
        for (int j = 0; j < R; j++) for (int g = 0; g < G; g++) E("  if (n0 + %d < N) Y[(n0 + %d) * ldy + tr + %d * MR] = f%d_%d * scale;\n", g, g, j, j, g);
        E(" }\n");
    } else {
        E(" __local float red[%d];\n", 128 * R * G);
        for (int j = 0; j < R; j++) for (int g = 0; g < G; g++) E(" red[(%d * %d + ks) * RL + rl] = f%d_%d;\n", j * G + g, KS, j, g);
        E(" barrier(CLK_LOCAL_MEM_FENCE);\n");
        E(" for (int o = lid; o < RL * %d; o += 128) { const int r2 = o %% RL, jg = o / RL, j = jg / %d, g = jg %% %d, t2 = get_group_id(0) * RL + r2; float s = 0.f;\n", R * G, G, G);
        E("  for (int k = 0; k < %d; k++) s += red[(jg * %d + k) * RL + r2];\n", KS, KS);
        E("  if (t2 < MR && n0 + g < N) Y[(n0 + g) * ldy + t2 + j * MR] = s * scale; }\n");
    }
    E("}\n");
#undef E
    return s;
}
typedef struct { int r, g, ks; cl_kernel k; } CmK; static CmK cmk[64]; static int ncmk;
static cl_kernel get_cm(int r, int g, int ks) {
    for (int i = 0; i < ncmk; i++) if (cmk[i].r == r && cmk[i].g == g && cmk[i].ks == ks) return cmk[i].k;
    char *src = gen_cm(r, g, ks); cl_int e; cl_program p = p_clCreateProgramWithSource(ctx, 1, (const char **)&src, NULL, &e); CK(e);
    const char *opt = getenv("GPUOFF_CLOPT") ? getenv("GPUOFF_CLOPT") : "-cl-fast-relaxed-math";
    if (p_clBuildProgram(p, 1, &dev, opt, NULL, NULL)) { static char log[1 << 15]; p_clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); fprintf(stderr, "gpuoff gen_cm(%d,%d,%d): %s\n", r, g, ks, log); exit(1); }
    free(src); cl_kernel k = p_clCreateKernel(p, "g_cm", &e); CK(e);
    if (ncmk < 64) cmk[ncmk++] = (CmK){ r, g, ks, k };
    return k;
}

// ------------------------------------------------------------------ matrices
struct GpuMat { int fmt, M, K, nb, g0, bb, cm, Mp; size_t stride; cl_mem w; size_t woff; cl_mem bs; cl_mem wc, db; const uint8_t *src; };

// c-major repack of rows [g0*4, M): WC uint4[K/16][Mp], DB uint[K/32][Mp] (fp16 d | int16 block sum << 16)
static int repack_cm(GpuMat *m, const uint8_t *data) {
    const int Mp = m->M - m->g0 * 4, nb = m->nb, q4 = m->fmt == GPU_Q4X4;
    Region *wr = new_region_pol((size_t)Mp * m->K, 0), *dr = new_region_pol((size_t)Mp * nb * 4, 0); if (!wr || !dr) return -1;
    for (int r = 0; r < Mp; r++) {
        const int R = m->g0 * 4 + r; const uint8_t *grp = data + (size_t)(R / 4) * m->stride; const int rr = R & 3;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = grp + (size_t)b * m->bb; int8_t w[32]; int s = 0;
            for (int k = 0; k < 32; k++) {
                if (q4) { uint8_t v = blk[8 + 16 * ((k & 15) >> 2) + 4 * rr + (k & 3)]; w[k] = k < 16 ? (int8_t)(uint8_t)(v << 4) : (int8_t)(v & 0xF0); }
                else w[k] = (int8_t)blk[8 + 16 * (k >> 2) + 4 * rr + (k & 3)];
                s += w[k];
            }
            memcpy(wr->p + ((size_t)(2 * b) * Mp + r) * 16, w, 16); memcpy(wr->p + ((size_t)(2 * b + 1) * Mp + r) * 16, w + 16, 16);
            uint16_t h; memcpy(&h, blk + 2 * rr, 2);
            if (q4) { float f = fp16_f32(h) * 0.0625f; h = f32_fp16(f); }   // q4 weights are stored x16
            uint32_t v = h | ((uint32_t)(uint16_t)(int16_t)s << 16); memcpy(dr->p + ((size_t)b * Mp + r) * 4, &v, 4);
        }
    }
    clean_range(wr->p, (size_t)Mp * m->K); clean_range(dr->p, (size_t)Mp * nb * 4);
    m->wc = wr->m; m->db = dr->m; m->Mp = Mp; m->cm = 1;
    if (!getenv("GPUOFF_WION")) {   // ION 4 KB pages thrash the GPU SMMU: move the GPU copy into a KGSL allocation
        Src sa = { wr->p, (size_t)Mp * m->K }, sb = { dr->p, (size_t)Mp * nb * 4 };
        cl_mem a = kgsl_buffer(sa.n, fill_copy, &sa), b = kgsl_buffer(sb.n, fill_copy, &sb);
        if (a && b) { m->wc = a; m->db = b; drop_region(wr); drop_region(dr); } else fprintf(stderr, "gpuoff: kgsl weight buffer failed, using ION\n");
        if (getenv("GPUOFF_VERB")) fprintf(stderr, "gpuoff: repacked %d rows into %s\n", Mp, a && b ? "kgsl" : "ion");
    }
    return 0;
}

GpuMat *gpu_mat_x4(int fmt, const uint8_t *data, int M, int K, size_t stride, int gpu_row0) {
    const int repack = (fmt & GPU_REPACK) || (getenv("GPUOFF_REPACK") && atoi(getenv("GPUOFF_REPACK"))); fmt &= ~GPU_REPACK;
    if (!ready || M % 4 || K % 32 || (fmt != GPU_Q8X4 && fmt != GPU_Q4X4)) return NULL;
    const int bb = fmt == GPU_Q8X4 ? 136 : 72;
    if (stride != (size_t)(K / 32) * bb) { fprintf(stderr, "gpuoff: unexpected stride %zu\n", stride); return NULL; }
    GpuMat *m = calloc(1, sizeof *m); m->fmt = fmt; m->M = M; m->K = K; m->nb = K / 32; m->stride = stride; m->src = data; m->bb = bb;
    m->g0 = (gpu_row0 < 0 ? 0 : gpu_row0) / 4; int ng = M / 4 - m->g0;
    if (repack) { if (repack_cm(m, data)) { free(m); return NULL; } return m; }
    const Region *r = find_region(data);
    if (r) { m->w = r->m; m->woff = (size_t)(data - r->p) + (size_t)m->g0 * stride; }
    else {   // copy the GPU-eligible rows once
        // weights are written once, so they may use a non-coherent (writeback) import + one cache clean
        const int coh = !getenv("GPUOFF_WNC"); Region *c = new_region_pol((size_t)ng * stride, coh); if (!c) { free(m); return NULL; }
        memcpy(c->p, data + (size_t)m->g0 * stride, (size_t)ng * stride); if (!coh) clean_range(c->p, (size_t)ng * stride); m->w = c->m; m->woff = 0;
    }
    const int bcoh = !getenv("GPUOFF_WNC"); Region *b = new_region_pol((size_t)ng * m->nb * 8, bcoh); if (!b) { free(m); return NULL; }
    int16_t *bs = (int16_t *)b->p;
    for (int g = 0; g < ng; g++) {
        const uint8_t *grp = data + (size_t)(m->g0 + g) * stride;
        for (int bk = 0; bk < m->nb; bk++) {
            const uint8_t *blk = grp + (size_t)bk * bb + 8; int s[4] = { 0, 0, 0, 0 };
            if (fmt == GPU_Q8X4) { for (int c = 0; c < 8; c++) for (int rr = 0; rr < 4; rr++) for (int j = 0; j < 4; j++) s[rr] += (int8_t)blk[16 * c + 4 * rr + j]; }
            else for (int c = 0; c < 4; c++) for (int rr = 0; rr < 4; rr++) for (int j = 0; j < 4; j++) {
                uint8_t v = blk[16 * c + 4 * rr + j]; s[rr] += (int8_t)(uint8_t)(v << 4) + (int8_t)(v & 0xF0); }
            for (int rr = 0; rr < 4; rr++) bs[((size_t)g * m->nb + bk) * 4 + rr] = (int16_t)s[rr];
        }
    }
    if (!bcoh) clean_range(b->p, (size_t)ng * m->nb * 8);
    m->bs = b->m;
    return m;
}
GpuMat *gpu_mat_q8x4(const uint8_t *data, int M, int K, size_t stride, int gpu_row0) { return gpu_mat_x4(GPU_Q8X4, data, M, K, stride, gpu_row0); }

// ------------------------------------------------------------------ jobs
enum { NSLOT = 8, XMAXK = 16384, YMAX = 16 * 16384 };
typedef struct {
    // posted by the caller
    GpuMat *m; int r0, r1, nrep, rstride, N, ldy; float scale; float *y;
    const int8_t *xq[16]; const float *xd[16];
    // filled at submit
    volatile int *flag; int *xo; uint8_t *xs; float *xds, *ys; cl_mem flagm, xom, xsm, xdsm, ysm;
    int y_staged; double t_post, t_sub; cl_event ev;
} Job;
static Job slot[NSLOT];
static volatile int post_seq, sub_seq, wait_seq;   // tickets are 1-based sequence numbers
static int drv_on; static pthread_t drv_th; static volatile int drv_stop;
static GpuStats st; static int xnc = 1;
#include <arm_neon.h>
// x -> x^0x80 (unsigned for qcom_dot8_acc) while staging, so the kernel spends no ALU on it
static void xorcpy(uint8_t *d, const int8_t *s, int K) { const uint8x16_t m = vdupq_n_u8(0x80); int k = 0; for (; k + 16 <= K; k += 16) vst1q_u8(d + k, veorq_u8(vld1q_u8((const uint8_t *)s + k), m)); for (; k < K; k++) d[k] = (uint8_t)s[k] ^ 0x80; }

static void submit(Job *j, int ticket) {
    GpuMat *m = j->m; const int N = j->N, K = m->K, nb = m->nb;
    // x: in place if every token sits in one gpu region, else staged
    cl_mem X = NULL, XD = NULL; const Region *rx = find_region(j->xq[0]), *rd = find_region(j->xd[0]);
    for (int n = 1; n < N && rx; n++) if (find_region(j->xq[n]) != rx) rx = NULL;
    for (int n = 1; n < N && rd; n++) if (find_region(j->xd[n]) != rd) rd = NULL;
    if (xnc || m->cm) rx = NULL;   /* cm kernels want x^0x80, done while staging */
    if (xnc) rd = NULL;   // non-coherent staging: the GPU caches x (IO-coherent reads bypass its L2)
    if (rx) { X = rx->m; for (int n = 0; n < N; n++) j->xo[n] = (int)((const uint8_t *)j->xq[n] - rx->p); }
    else { X = j->xsm; for (int n = 0; n < N; n++) { if (m->cm) xorcpy(j->xs + (size_t)n * K, j->xq[n], K); else memcpy(j->xs + (size_t)n * K, j->xq[n], K); j->xo[n] = n * K; } if (xnc) clean_range(j->xs, (size_t)N * K); }
    if (rd) { XD = rd->m; for (int n = 0; n < N; n++) j->xo[16 + n] = (int)((const uint8_t *)j->xd[n] - rd->p) / 4; }
    else { XD = j->xdsm; for (int n = 0; n < N; n++) { memcpy(j->xds + (size_t)n * nb, j->xd[n], nb * 4); j->xo[16 + n] = n * nb; } if (xnc) clean_range(j->xds, (size_t)N * nb * 4); }
    clean_range(j->xo, 128);
    // y: in place (gpu region) or staged as [N][rows]
    cl_mem Y; int ldy, yoff; const Region *ry = find_region(j->y);
    if (ry) { Y = ry->m; ldy = j->ldy; yoff = (int)(((const uint8_t *)j->y - ry->p) / 4) + j->r0; j->y_staged = 0; }
    else { Y = j->ysm; ldy = (j->r1 - j->r0) * j->nrep; yoff = 0; j->y_staged = 1; }
    if (m->cm) {   // repacked copy: rows across lanes; split K across KS lanes when the slice has few rows
        const int rows = j->r1 - j->r0, nrep = j->nrep; int G = force_nt, KS = force_sk, R = force_r;
        if (!G) G = N <= 1 ? 1 : N <= 2 ? 2 : 4;
        int ntg = (N + G - 1) / G;
        if (!R) R = rows % 4 == 0 && rows / 4 * nrep * ntg >= 2048 ? 4 : rows % 2 == 0 && rows / 2 * nrep * ntg >= 2048 ? 2 : 1;
        if (!KS) { KS = 1; while (KS < 32 && rows / R * nrep * ntg * KS < 2048 && nb / (KS * 2) >= 2) KS *= 2; }
        if (rows % R) R = 1;
        while (KS > 1 && R > 1 && R * G * 128 * 4 > 32768) R /= 2;   // local memory for the K reduction
        if (KS > 1 && G * 128 * 4 > 32768) G = 8, ntg = (N + G - 1) / G;
        cl_kernel k = get_cm(R, G, KS); int a = 0, Mp = m->Mp, rbase = j->r0 - m->g0 * 4, nbv = nb, rs = j->rstride, yrs = j->y_staged ? rows : j->rstride;
        CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &m->wc)); CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &m->db));
        CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &X)); CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &XD));
        CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &Y)); CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &j->xom));
        CK(p_clSetKernelArg(k, a++, sizeof(int), &Mp)); CK(p_clSetKernelArg(k, a++, sizeof(int), &rbase)); CK(p_clSetKernelArg(k, a++, sizeof(int), &rows));
        CK(p_clSetKernelArg(k, a++, sizeof(int), &nbv)); CK(p_clSetKernelArg(k, a++, sizeof(int), &j->N)); CK(p_clSetKernelArg(k, a++, sizeof(int), &ldy));
        CK(p_clSetKernelArg(k, a++, sizeof(int), &yoff)); CK(p_clSetKernelArg(k, a++, sizeof(int), &rs)); CK(p_clSetKernelArg(k, a++, sizeof(int), &yrs));
        CK(p_clSetKernelArg(k, a++, sizeof(float), &j->scale));
        const int RL = 128 / KS, MR = rows / R; size_t gs[3] = { (size_t)((MR + RL - 1) / RL) * 128, (size_t)ntg, (size_t)nrep }, ls[3] = { 128, 1, 1 };
        *j->flag = 0;
        CK(p_clEnqueueNDRangeKernel(q, k, 3, NULL, gs, ls, 0, NULL, getenv("GPUOFF_PROF") ? &j->ev : NULL));
        goto done_kernel;
    }
    // kernel choice: plenty of 4-row groups -> one work-item per group; few groups and long K -> split K
    const int ng = (j->r1 - j->r0) / 4, nrep = j->nrep; int nt = force_nt, sk = force_sk;
    if (!nt) nt = N <= 1 ? 1 : N <= 2 ? 2 : N <= 4 ? 4 : 8;
    if (!force_nt && !force_sk) sk = ng * nrep * ((N + nt - 1) / nt) >= 1024 ? 0 : (nb >= 128 ? 32 : nb >= 32 ? 8 : 0);
    int ni = nt_idx(nt), wgs = wgs_for(NTS[ni]); cl_kernel k = get_kernel(m->fmt == GPU_Q4X4, ni, sk);
    int a = 0; cl_ulong woff = m->woff + (size_t)(j->r0 / 4 - m->g0) * m->stride;
    int bsoff = (j->r0 / 4 - m->g0) * nb;
    int nbv = nb, stv = (int)m->stride, rstride = j->rstride, yrstride = j->y_staged ? j->r1 - j->r0 : j->rstride;   // staged: [N][nrep][R]
    CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &m->w)); CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &m->bs));
    CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &X)); CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &XD));
    CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &Y)); CK(p_clSetKernelArg(k, a++, sizeof(cl_mem), &j->xom));
    CK(p_clSetKernelArg(k, a++, sizeof(cl_ulong), &woff)); CK(p_clSetKernelArg(k, a++, sizeof(int), &bsoff)); CK(p_clSetKernelArg(k, a++, sizeof(int), &ng));
    CK(p_clSetKernelArg(k, a++, sizeof(int), &nbv)); CK(p_clSetKernelArg(k, a++, sizeof(int), &stv));
    CK(p_clSetKernelArg(k, a++, sizeof(int), &j->N)); CK(p_clSetKernelArg(k, a++, sizeof(int), &ldy));
    CK(p_clSetKernelArg(k, a++, sizeof(int), &yoff)); CK(p_clSetKernelArg(k, a++, sizeof(int), &rstride)); CK(p_clSetKernelArg(k, a++, sizeof(int), &yrstride)); CK(p_clSetKernelArg(k, a++, sizeof(float), &j->scale));
    size_t gs[3], ls[3] = { (size_t)wgs, 1, 1 }; int ntg = (N + nt - 1) / nt;
    if (sk) { int gpw = wgs / sk; gs[0] = (size_t)((ng + gpw - 1) / gpw) * wgs; } else gs[0] = (size_t)((ng + wgs - 1) / wgs) * wgs;
    gs[1] = ntg; gs[2] = nrep;
    *j->flag = 0;
    CK(p_clEnqueueNDRangeKernel(q, k, 3, NULL, gs, ls, 0, NULL, NULL));
done_kernel:
    { int fi = 64; CK(p_clSetKernelArg(k_done, 0, sizeof(cl_mem), &j->flagm)); CK(p_clSetKernelArg(k_done, 1, sizeof(int), &fi)); CK(p_clSetKernelArg(k_done, 2, sizeof(int), &ticket)); }
    size_t one = 1; CK(p_clEnqueueNDRangeKernel(q, k_done, 1, NULL, &one, &one, 0, NULL, NULL));
    CK(p_clFlush(q));
    j->t_sub = gnow();
}

static void *driver(void *arg) {
    int cpu = (int)(intptr_t)arg;
    if (cpu >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }
    while (!drv_stop) {
        int p = __atomic_load_n(&post_seq, __ATOMIC_ACQUIRE);
        if (sub_seq < p) { int t = sub_seq + 1; submit(&slot[(t - 1) % NSLOT], t); __atomic_store_n(&sub_seq, t, __ATOMIC_RELEASE); }
        else __asm__ volatile("yield");
    }
    return NULL;
}

int gpu_gemm_async_rep(GpuMat *m, int r0, int r1, int nrep, int rstride, const int8_t *const *xq, const float *const *xd, int N,
                       float *y, int ldy, float scale) {
    if (nrep < 1) nrep = 1;
    int last = r1 + (nrep - 1) * rstride;
    if (!m || N < 1 || N > 16 || r0 % 4 || r1 % 4 || rstride % 4 || r0 < m->g0 * 4 || last > m->M || r1 <= r0 || m->K > XMAXK || N * (r1 - r0) * nrep > YMAX) {
        fprintf(stderr, "gpuoff: bad gemm request (r0 %d r1 %d nrep %d N %d)\n", r0, r1, nrep, N); return 0; }
    int t = post_seq + 1;
    while (wait_seq < t - NSLOT) __asm__ volatile("yield");   // slot reuse: caller must have waited for t-NSLOT
    Job *j = &slot[(t - 1) % NSLOT];
    j->m = m; j->r0 = r0; j->r1 = r1; j->nrep = nrep; j->rstride = rstride; j->N = N; j->ldy = ldy; j->scale = scale; j->y = y;
    for (int n = 0; n < N; n++) { j->xq[n] = xq[n]; j->xd[n] = xd[n]; }
    j->t_post = gnow();
    if (drv_on) __atomic_store_n(&post_seq, t, __ATOMIC_RELEASE);
    else { post_seq = t; submit(j, t); sub_seq = t; }
    return t;
}
int gpu_gemm_async(GpuMat *m, int r0, int r1, const int8_t *const *xq, const float *const *xd, int N, float *y, int ldy, float scale) {
    return gpu_gemm_async_rep(m, r0, r1, 1, 0, xq, xd, N, y, ldy, scale);
}

void gpu_wait(int t) {
    if (t <= 0) return;
    Job *j = &slot[(t - 1) % NSLOT]; double t0 = gnow();
    while (__atomic_load_n(&sub_seq, __ATOMIC_ACQUIRE) < t || *j->flag != t) {
        __asm__ volatile("yield");
        if (gnow() - t0 > 2.0) { fprintf(stderr, "gpuoff: job %d timed out\n", t); p_clFinish(q); break; }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (getenv("GPUOFF_FINISH")) p_clFinish(q);
    double t1 = gnow();
    if (j->y_staged) {
        const int R = j->r1 - j->r0;
        for (int n = 0; n < j->N; n++) for (int i = 0; i < j->nrep; i++)
            memcpy(j->y + (size_t)n * j->ldy + j->r0 + (size_t)i * j->rstride, j->ys + ((size_t)n * j->nrep + i) * R, (size_t)R * 4);
    }
    if (j->ev) { cl_ulong a, b; p_clWaitForEvents(1, &j->ev); p_clGetEventProfilingInfo(j->ev, CL_PROFILING_COMMAND_START, 8, &a, 0); p_clGetEventProfilingInfo(j->ev, CL_PROFILING_COMMAND_END, 8, &b, 0); st.kernel_us += (b - a) * 1e-3; p_clReleaseEvent(j->ev); j->ev = NULL; }
    st.jobs++; st.submit_us += (j->t_sub - j->t_post) * 1e6; st.wait_us += (t1 - t0) * 1e6; st.gpu_rows += (j->r1 - j->r0) * j->nrep;
    if (t > wait_seq) wait_seq = t;
}
void gpu_stats(GpuStats *s, int reset) { if (s) *s = st; if (reset) memset(&st, 0, sizeof st); }

// ------------------------------------------------------------------ init
int gpu_init(int driver_cpu) {
    if (ready) return 0;
    ionfd = open("/dev/ion", O_RDONLY | O_CLOEXEC); if (ionfd < 0) { perror("gpuoff: /dev/ion"); return -1; }
    cl_load();
    cl_platform_id pl; if (p_clGetPlatformIDs(1, &pl, NULL) || p_clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dev, NULL)) return -1;
    cl_int e; cl_context_properties props[] = { CL_CONTEXT_PERF_HINT_QCOM, CL_PERF_HINT_HIGH_QCOM, CL_CONTEXT_PRIORITY_HINT_QCOM, CL_PRIORITY_HINT_HIGH_QCOM, 0 };
    ctx = p_clCreateContext(getenv("GPUOFF_NOHINT") ? NULL : props, 1, &dev, NULL, NULL, &e);
    if (e) { ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &e); if (e) return -1; }
    q = p_clCreateCommandQueue(ctx, dev, getenv("GPUOFF_PROF") ? CL_QUEUE_PROFILING_ENABLE : 0, &e); if (e) return -1;
    ready = 1;
    cl_program p = build("-DNT=1 -DWGS=64"); if (!p) return -1;
    k_done = p_clCreateKernel(p, "done", &e); CK(e);
    // job slots: args, flag, x/xd/y staging in one region each
    for (int i = 0; i < NSLOT; i++) {
        size_t xb = (size_t)16 * XMAXK, db = (size_t)16 * (XMAXK / 32) * 4, yb = (size_t)YMAX * 4;
        xnc = !(getenv("GPUOFF_XCOH") && atoi(getenv("GPUOFF_XCOH")));
        Region *a = new_region(4096), *xs = new_region_pol(xb, !xnc), *ds = new_region_pol(db, !xnc), *ys = new_region(yb);
        if (!a || !xs || !ds || !ys) return -1;
        Job *j = &slot[i]; j->xo = (int *)a->p; j->flag = (volatile int *)a->p + 64; j->flagm = a->m; j->xom = a->m;
        j->xs = xs->p; j->xsm = xs->m; j->xds = (float *)ds->p; j->xdsm = ds->m; j->ys = (float *)ys->p; j->ysm = ys->m;
        if (getenv("GPUOFF_XKGSL")) {   // activations in KGSL memory, kept mapped (CPU cached; cleaned after each write)
            j->xsm = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, xb, NULL, &e); CK(e);
            j->xs = p_clEnqueueMapBuffer(q, j->xsm, CL_TRUE, CL_MAP_WRITE, 0, xb, 0, NULL, NULL, &e); CK(e);
            j->xdsm = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, db, NULL, &e); CK(e);
            j->xds = p_clEnqueueMapBuffer(q, j->xdsm, CL_TRUE, CL_MAP_WRITE, 0, db, 0, NULL, NULL, &e); CK(e);
            if (getenv("GPUOFF_XKGSL")[0] == '2') {   // XO args too
                j->xom = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, 4096, NULL, &e); CK(e);
                j->xo = p_clEnqueueMapBuffer(q, j->xom, CL_TRUE, CL_MAP_WRITE, 0, 4096, 0, NULL, NULL, &e); CK(e);
            }
        }
    }
    if (driver_cpu >= 0) { drv_stop = 0; drv_on = 1; pthread_create(&drv_th, NULL, driver, (void *)(intptr_t)driver_cpu); }
    return 0;
}
void gpu_shutdown(void) {
    if (!ready) return;
    if (drv_on) { drv_stop = 1; pthread_join(drv_th, NULL); drv_on = 0; }
    p_clFinish(q);
    for (int i = 0; i < nreg; i++) { p_clReleaseMemObject(reg[i].m); munmap(reg[i].p, reg[i].n); close(reg[i].fd); }
    nreg = 0; ready = 0;
}
