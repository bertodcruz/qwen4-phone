#include <stdio.h>
#include "draft.h"
#include <stdlib.h>
#include <string.h>

// ---------------- prompt lookup (n-gram) ----------------
typedef struct { int maxng, ngmin; } NG;
static void ng_observe(Drafter *d, const int *t, const float *h, int p, int n) { (void)d; (void)t; (void)h; (void)p; (void)n; }
static int ng_draft(Drafter *d, const int *ctx, int len, int K, int *out) {
    NG *g = d->self; int nd = 0;
    for (int n = g->maxng; n >= g->ngmin && K > 0 && !nd; n--) {
        if (len < n + 1) continue;
        for (int j = len - n - 1; j >= 0; j--) {   // most recent earlier occurrence of the last n tokens
            if (memcmp(ctx + j, ctx + len - n, n * 4)) continue;
            for (int q = j + n; q < len && nd < K; q++) out[nd++] = ctx[q];
            break;
        }
    }
    return nd;
}
static void nop_reset(Drafter *d) { (void)d; }
Drafter *drafter_ngram(int maxng, int ngmin) {
    Drafter *d = calloc(1, sizeof *d); NG *g = calloc(1, sizeof *g); g->maxng = maxng; g->ngmin = ngmin;
    d->observe = ng_observe; d->draft = ng_draft; d->reset = nop_reset; d->self = g; return d;
}

// ---------------- MTP head ----------------
typedef struct {
    Model *m; State *ms, *ms0, *mse; float *H; int HE, mv, mv0, chain, max_ctx; float pth, pskip; float *hb;
    int prompt_done;
    int last_nd; float ema, a_lo, a_pth, a_rate;   // adaptive stop (NORD_PTH_ADAPT="pth_hi:ema_lo:rate"): pth -> pth_hi while EMA accept < ema_lo
} MT;
static void mt_observe(Drafter *d, const int *t, const float *h, int p, int n) {
    MT *x = d->self; (void)t;
    memcpy(x->H + (size_t)p * x->HE, h, (size_t)n * x->HE * 4);
    if (x->last_nd > 0) { float r = (float)(n - 1) / x->last_nd; if (r > 1) r = 1; x->ema += x->a_rate * (r - x->ema); x->last_nd = 0; }
}
static int mt_draft(Drafter *d, const int *ctx, int len, int K, int *out) {
    MT *x = d->self; Model *m = x->m; const int HE = x->HE, P = len - 1;
    if (K <= 0) return 0;
    double t0 = now_sec(); float pm = 1; int tok = -1, nlast = 1;
    // catch the MTP KV up: position p pairs token ctx[p] with the target row of p-1
    for (int p = x->mv; p <= P; p += NORD_MAXT) {
        int n = P + 1 - p < NORD_MAXT ? P + 1 - p : NORD_MAXT;
        tok = mtp_forward(m, x->ms, ctx + p, x->H + (size_t)(p - 1) * HE, n, p, x->hb, p + n > P, &pm); nlast = n; mtp_prof[8]++;
    }
    double tc = now_sec(); mtp_prof[5] += tc - t0;
    if (nlast > 1) memmove(x->hb, x->hb + (size_t)(nlast - 1) * HE, HE * 4);
    x->mv = P + 1;
    int nd = 0; float pth = x->pth;
    if (x->a_rate > 0 && x->ema < x->a_lo) pth = x->a_pth;
    if (pm >= x->pskip) out[nd++] = tok;
    for (int i = 1; nd && i < x->chain && i < K && (pth <= 0 || pm >= pth); i++)
    { int t = mtp_forward(m, x->ms, &out[nd - 1], x->hb, 1, P + i, x->hb, 1, &pm); out[nd++] = t; mtp_prof[7]++; }
    mtp_prof[6] += now_sec() - tc; x->last_nd = nd;
    d->t_draft += now_sec() - t0; d->n_calls++;
    return nd;
}
static void mt_reset(Drafter *d) {
    MT *x = d->self; x->ema = 1; x->last_nd = 0;
    if (!x->ms0) { x->ms0 = mtp_state_new(x->m, x->max_ctx); state_copy(x->m, x->ms0, x->ms, 1); x->mv0 = x->mv; }
    else { state_copy(x->m, x->ms, x->ms0, 1); x->mv = x->mv0; }
}
Drafter *drafter_mtp(Model *m, int max_ctx, int chain, float pth, float pskip) {
    Drafter *d = calloc(1, sizeof *d); MT *x = calloc(1, sizeof *x);
    x->m = m; x->max_ctx = max_ctx; x->HE = m->hc * m->n_embd; x->chain = chain; x->pth = pth; x->pskip = pskip;
    x->ema = 1; { const char *e = getenv("NORD_PTH_ADAPT"); if (e) sscanf(e, "%f:%f:%f", &x->a_pth, &x->a_lo, &x->a_rate); }
    x->ms = mtp_state_new(m, max_ctx); x->mse = mtp_state_new(m, max_ctx);
    x->H = calloc((size_t)(max_ctx + 1 + NORD_MAXT) * x->HE, 4); x->H += x->HE;   // H[-1] = zeros
    x->hb = malloc((size_t)NORD_MAXT * x->HE * 4);
    d->observe = mt_observe; d->draft = mt_draft; d->reset = mt_reset; d->self = x; return d;
}
void drafter_mtp_set(Drafter *d, int chain, float pth, float pskip) { MT *x = d->self; x->chain = chain; x->pth = pth; x->pskip = pskip; }
// run the MTP over the prompt now (part of prefill), so the first draft has no catch-up to do
void drafter_mtp_prefill(Drafter *d, const int *ctx, int np) {
    MT *x = d->self;
    for (int p = x->mv; p < np; p += NORD_MAXT) { int n = np - p < NORD_MAXT ? np - p : NORD_MAXT; mtp_forward(x->m, x->ms, ctx + p, x->H + (size_t)(p - 1) * x->HE, n, p, NULL, 0, NULL); }
    x->mv = np;
}

// ---------------- chain ----------------
typedef struct { Drafter *a, *b; } CH;
static void ch_observe(Drafter *d, const int *t, const float *h, int p, int n) { CH *c = d->self; c->a->observe(c->a, t, h, p, n); c->b->observe(c->b, t, h, p, n); }
static int ch_draft(Drafter *d, const int *ctx, int len, int K, int *out) {
    CH *c = d->self; int nd = c->a->draft(c->a, ctx, len, K, out);
    return nd ? nd : c->b->draft(c->b, ctx, len, K, out);
}
static void ch_reset(Drafter *d) { CH *c = d->self; c->a->reset(c->a); c->b->reset(c->b); }
Drafter *drafter_chain(Drafter *a, Drafter *b) {
    Drafter *d = calloc(1, sizeof *d); CH *c = calloc(1, sizeof *c); c->a = a; c->b = b;
    d->observe = ch_observe; d->draft = ch_draft; d->reset = ch_reset; d->self = c; return d;
}

// forget everything (new conversation): empty MTP KV, no target rows
void drafter_mtp_clear(Drafter *d) { MT *x = d->self; state_copy(x->m, x->ms, x->mse, 1); x->mv = 0; x->ema = 1; x->last_nd = 0; }

// snapshot / restore of the MTP KV + catch-up position (serve mode: cached system prompt)
void *drafter_mtp_save(Drafter *d, void *snap, int max_ctx) {
    MT *x = d->self; State *s = snap ? snap : mtp_state_new(x->m, max_ctx);
    x->ms->n_past = x->mv; state_copy_prefix(x->m, s, x->ms, 1); s->n_past = x->mv;
    if (!s->h_out) s->h_out = malloc((size_t)x->HE * 4);   // the target row the next catch-up pairs with: later requests may overwrite H
    memcpy(s->h_out, x->H + (size_t)(x->mv - 1) * x->HE, (size_t)x->HE * 4); return s;
}
void drafter_mtp_restore(Drafter *d, void *snap) { MT *x = d->self; State *s = snap; state_copy_prefix(x->m, x->ms, s, 1); x->mv = s->n_past;
    if (s->h_out && x->mv > 0) memcpy(x->H + (size_t)(x->mv - 1) * x->HE, s->h_out, (size_t)x->HE * 4); }
