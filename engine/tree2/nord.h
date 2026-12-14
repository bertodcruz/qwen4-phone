// nord: single-model inference engine for qwen4exp (Qwen4-35B-A3B) decode on a phone.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifndef NORD_MAXT
#define NORD_MAXT 16          // max tokens per forward (multi-token verification); tree verify wants 32 (-DNORD_MAXT=32)
#endif

// ---------------- gguf ----------------
enum { GT_F32 = 0, GT_F16 = 1, GT_Q4_0 = 2, GT_Q4_1 = 3, GT_Q8_0 = 8, GT_IQ2_XXS = 16, GT_IQ2_XS = 17,
       GT_IQ3_XXS = 18, GT_IQ4_NL = 20, GT_IQ3_S = 21, GT_BF16 = 30,
       GT_Q2R = 200, GT_Q3R = 201, GT_Q4S = 202, GT_Q8S = 203, GT_Q4T = 204 };   // Q4S/Q8S: tools/dquant   // nord-only: 4-row interleaved affine 2/3-bit, 64-wide blocks

typedef struct { const char *name; int nlen; int type; int ndim; int64_t ne[4]; const uint8_t *data; size_t nbytes; } GTensor;
typedef struct { const char *key; int klen; int type; const uint8_t *val; } GKV;
typedef struct {
    int fd; uint8_t *map; size_t size;
    int n_kv; GKV *kv; int n_t; GTensor *t;
} GGUF;

int  gguf_open(GGUF *g, const char *path);
const GTensor *gguf_find(const GGUF *g, const char *name);
void gguf_release(GGUF *g);
int gguf_open_raw(GGUF *g, const char *path);   // drop resident pages + page cache of the mapping, no readahead
const GKV *gguf_kv(const GGUF *g, const char *key);
uint32_t gguf_u32(const GGUF *g, const char *key, uint32_t def);
float    gguf_f32(const GGUF *g, const char *key, float def);
// array accessors: returns count, fills out (converted)
int gguf_arr_u64(const GGUF *g, const char *key, uint64_t *out, int max);
int gguf_arr_i64(const GGUF *g, const char *key, int64_t *out, int max); // ints/bools of any width
const uint8_t *gguf_arr_raw(const GGUF *g, const char *key, int *type, uint64_t *n);
size_t gt_row_bytes(int type, int64_t n);
const char *gt_name(int type);

// ---------------- numeric helpers ----------------
float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
static inline float bf16_to_f32(uint16_t h) { union { uint32_t u; float f; } v; v.u = (uint32_t)h << 16; return v.f; }
void dequant_row(int type, const void *src, float *dst, int64_t n);   // reference dequant (gguf formats)

// ---------------- weights ----------------
// Formats. *X4 formats store 4 rows interleaved per 32-block; the rest are row-major in gguf block layout.
enum { NF_F32 = 1, NF_Q8X4, NF_Q4X4, NF_Q41X4, NF_IQ2XXS, NF_IQ2XS, NF_IQ3XXS, NF_IQ3S, NF_Q2R, NF_Q3R, NF_Q8S, NF_NVQ2, NF_Q4S, NF_Q4SA, NF_Q4T, NF_Q4TA, NF_IQ4X4 };   // Q4SA: Q4S data, activations per 64 (Q8B64)   // NVQ2: Mat.data = 512 B codebooks + M rows (stride bytes)
#define NF_IS_X4(f) ((f) == NF_Q8X4 || (f) == NF_Q4X4 || (f) == NF_Q41X4 || (f) == NF_Q2R || (f) == NF_Q3R || (f) == NF_Q8S || (f) == NF_Q4S || (f) == NF_Q4SA || (f) == NF_Q4T || (f) == NF_Q4TA || (f) == NF_IQ4X4)
enum { ACT_F32 = 0, ACT_Q8 = 1, ACT_Q8K = 2, ACT_Q8B64 = 3 };   // Q8B64: int8 blocks of 64 with float d and s = d*sum(q)   // activation types a format consumes

typedef struct {
    int fmt, M, K;
    uint8_t *data;
    size_t stride;   // bytes per row (row formats) or per 4-row group (X4 formats)
    void *gpu; int gpu_r0;   // gpuglue.c: GPU copy of rows [gpu_r0, M) (NULL = CPU only)
    void *dsp; int dsp_r0;   // dspglue.c: HVX copy of rows [dsp_r0, M) in the shared DSP arena (NULL = CPU only)
} Mat;

int mat_act_type(const Mat *m);

// Quantized activations for up to NORD_MAXT tokens; per-token pointers so expert routing can gather for free.
typedef struct {
    int type, K, N;
    const float  *f[NORD_MAXT];   // ACT_F32
    const int8_t *q[NORD_MAXT];   // ACT_Q8 / ACT_Q8K
    const float  *d[NORD_MAXT];   // per block scale (32 for Q8, 256 for Q8K)
    const float  *s[NORD_MAXT];   // ACT_Q8: per-block fp16-rounded sum*d (for Q4_1)
    const float *src; int ldsrc;   // the float rows it was made from (quant_rows), so a job of another act type can requantize
} Act;

// storage for one token's quantized activation
typedef struct { int K; int8_t *q; float *d, *s; float *f; } ActBuf;
void act_quant(int type, const float *x, int K, ActBuf *b);   // fills b (b->K must be >= K)

// y[n*ldy + r] = scale * dot(row r, x_n) for r in [r0, r1)
void mat_mul_rows(const Mat *m, const Act *x, float *y, int ldy, float scale, int r0, int r1);

// ---------------- thread pool ----------------
typedef void (*pool_fn)(void *ctx, int unit, int tid);
void pool_init(int nthreads, const int *cpus);
void pool_run(pool_fn fn, void *ctx, int n_units);
int  pool_nthreads(void);
double now_sec(void);

// ---------------- model ----------------
typedef struct {
    Mat hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;   // down|inject merged, up
    float *hc_attn_norm, *hc_ffn_norm;                   // [hc*n_embd]
    int recurrent;
    // linear attention
    Mat qkvz, ba, ssm_out;
    float *conv_w;   // [conv_dim*4]
    float *dt_bias, *ssm_a, *ssm_norm;
    // full attention
    Mat wq, wk, wv, wo;
    float *q_norm, *k_norm;
    Mat idx_q, idx_k; float *idx_q_norm, *idx_k_norm;   // indexer (loaded, unused below 2k context)
    // ple
    int ple;
    Mat ple_key, ple_value;
    float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv_w; // conv [hc_dim*K]
    // moe
    Mat router;            // F32 [n_expert x n_embd]
    float *shexp_gate_inp; // [n_embd]
    Mat sh_gate, sh_up, sh_down;
    Mat *e_gate, *e_up, *e_down;  // per expert
} Layer;

typedef struct {
    int n_embd, n_layer, n_head, n_head_kv, head_dim, n_expert, n_expert_used, n_ff_exp, n_ff_sh;
    int hc, hc_lr, n_vocab, rope_dims;
    float rope_base, eps;
    int ssm_d_conv, ssm_d_state, ssm_n_group, ssm_dt_rank, ssm_d_inner;
    int ple_layer, ple_ngram, ple_heads_per_ngram, ple_n_heads, ple_dim, ple_conv_k, ple_eos;
    uint64_t ple_mult[8], ple_off[32], ple_vocab[32];
    int idx_heads, idx_dim, idx_topk;

    GGUF g;
    const GTensor *tok_embd, *ple_tab;
    Mat output, head_down, head_up; float *head_norm;
    Layer *L;

    uint8_t *arena; size_t arena_size, arena_used; size_t arena_huge;
    // MTP draft head (side file): layer L[n_layer], plus its own input/head mixers; reduced-vocab draft head
    int has_mtp; GGUF mg;
    Mat mtp_eh, mtp_head_down, mtp_head_up; float *mtp_enorm, *mtp_hnorm, *mtp_head_norm;
    Mat draft_out; int *draft_ids, n_draft;
} Model;
void nord_gpu_setup(Model *m);   // gpuglue.c
int nord_gpu_start(const Mat *w, const Act *x, float *y, int ldy, float scale, int *r_cpu);
void nord_gpu_wait(int ticket);
void nord_dsp_setup(Model *m);   // dspglue.c
int nord_dsp_start(const Mat *w, const Act *x, float *y, int ldy, float scale, int *r_cpu);
void nord_dsp_wait(int ticket);
void nord_dsp_report(void);

// Tree-shaped batch (tree verification / tree drafting). Row t of the batch has parent par[t] (< t, -1 for row 0) and depth
// dep[t]; rope position pos0 + dep[t]; it writes KV slot slot0 + t and attends to every slot < win plus the slots
// win + i for the bits i of vis[t] (its ancestors and itself). Recurrent layers (target only) follow par.
typedef struct {
    int n, pos0, win, slot0;
    int par[NORD_MAXT], dep[NORD_MAXT];
    uint64_t vis[NORD_MAXT];
} Tree;
void tree_finish(Tree *t, int n_past);   // fills dep, vis (ancestors-or-self), pos0 = win = slot0 = n_past from par[0..n)

typedef struct {
    int max_ctx, n_past;
    const Tree *tree;    // non-NULL: the next forward is a tree batch (spec must be set too for the target)
    float *gdn_state;    // [n_lin][H_v][S][S]
    float *conv_state;   // [n_lin][3][conv_dim]  (oldest first)
    float *ple_state;    // [hist][hc_dim]
    int   *tok_hist;     // tokens seen (for PLE n-grams)
    uint16_t *kc, *vc;   // [n_attn][max_ctx][n_kv*hd] fp16
    int *lin_idx, *attn_idx;
    // speculative verification
    int spec, spec_N, pending, cur_buf, n_lin;
    float *gdn_buf, *conv_save, *conv_in, *ple_save, *ple_norm;
    float *h_out;        // [MAXT][hc*n_embd] residual after the last layer (MTP input)
} State;

int  model_load(Model *m, const char *path, bool verbose);
State *state_new(const Model *m, int max_ctx);
void state_reset(const Model *m, State *s);
// run N tokens at positions n_past.. ; logits_out: [N][n_vocab] (all) or NULL; returns 0 ok
int  forward(Model *m, State *s, const int *tokens, int N, float *logits, bool all_logits);
void spec_commit(const Model *m, State *st, int a);
// after a tree spec forward: keep rows path[0..a) (path[0] = 0, each the child of the previous, increasing)
void spec_commit_tree(const Model *m, State *st, const int *path, int a);
void state_copy(const Model *m, State *d, const State *s, int is_mtp);
size_t nord_lock_anon(void);
void state_copy_prefix(const Model *m, State *d, const State *s, int is_mtp);   // different max_ctx ok, copies n_past rows
int  model_load_mtp(Model *m, const char *path, const char *vocab_path);
State *mtp_state_new(const Model *m, int max_ctx);
// MTP block for N tokens at positions pos0..: pairs (h[t], tokens[t]); writes h_out[t]; returns argmax draft of the last row
// want_logits 2: logits for every row (read them with mtp_topk); ms->tree may be set for a tree batch
int  mtp_forward(Model *m, State *ms, const int *tokens, const float *h, int N, int pos0, float *h_out, int want_logits, float *pmax);
int  mtp_topk(const Model *m, int row, int k, int *ids, float *probs);   // top-k draft ids + softmax probs of a row of the last call

// profiling
enum { P_EMB, P_HC, P_LIN_PROJ, P_GDN, P_ATTN_PROJ, P_ATTN, P_ROUTER, P_MOE_UP, P_MOE_DOWN, P_PLE, P_HEAD, P_MISC, P_COUNT };
extern double prof_t[P_COUNT];
extern double prof_bytes[P_COUNT];
extern const char *prof_names[P_COUNT];
