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
} MT;
static void mt_observe(Drafter *d, const int *t, const float *h, int p, int n) {
    MT *x = d->self; (void)t;
    memcpy(x->H + (size_t)p * x->HE, h, (size_t)n * x->HE * 4);
}
static int mt_draft(Drafter *d, const int *ctx, int len, int K, int *out) {
    MT *x = d->self; Model *m = x->m; const int HE = x->HE, P = len - 1;
    if (K <= 0) return 0;
    double t0 = now_sec(); float pm = 1; int tok = -1, nlast = 1;
    // catch the MTP KV up: position p pairs token ctx[p] with the target row of p-1
    for (int p = x->mv; p <= P; p += NORD_MAXT) {
        int n = P + 1 - p < NORD_MAXT ? P + 1 - p : NORD_MAXT;
        tok = mtp_forward(m, x->ms, ctx + p, x->H + (size_t)(p - 1) * HE, n, p, x->hb, p + n > P, &pm); nlast = n;
    }
    if (nlast > 1) memmove(x->hb, x->hb + (size_t)(nlast - 1) * HE, HE * 4);
    x->mv = P + 1;
    int nd = 0;
    if (pm >= x->pskip) out[nd++] = tok;
    for (int i = 1; nd && i < x->chain && i < K && (x->pth <= 0 || pm >= x->pth); i++)
    { int t = mtp_forward(m, x->ms, &out[nd - 1], x->hb, 1, P + i, x->hb, 1, &pm); out[nd++] = t; }
    d->t_draft += now_sec() - t0; d->n_calls++;
    return nd;
}
static void mt_reset(Drafter *d) {
    MT *x = d->self;
    if (!x->ms0) { x->ms0 = mtp_state_new(x->m, x->max_ctx); state_copy(x->m, x->ms0, x->ms, 1); x->mv0 = x->mv; }
    else { state_copy(x->m, x->ms, x->ms0, 1); x->mv = x->mv0; }
}
Drafter *drafter_mtp(Model *m, int max_ctx, int chain, float pth, float pskip) {
    Drafter *d = calloc(1, sizeof *d); MT *x = calloc(1, sizeof *x);
    x->m = m; x->max_ctx = max_ctx; x->HE = m->hc * m->n_embd; x->chain = chain; x->pth = pth; x->pskip = pskip;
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
void drafter_mtp_clear(Drafter *d) { MT *x = d->self; state_copy(x->m, x->ms, x->mse, 1); x->mv = 0; }

// snapshot / restore of the MTP KV + catch-up position (serve mode: cached system prompt)
void *drafter_mtp_save(Drafter *d, void *snap, int max_ctx) {
    MT *x = d->self; State *s = snap ? snap : mtp_state_new(x->m, max_ctx);
    x->ms->n_past = x->mv; state_copy_prefix(x->m, s, x->ms, 1); s->n_past = x->mv; return s;
}
void drafter_mtp_restore(Drafter *d, void *snap) { MT *x = d->self; State *s = snap; state_copy_prefix(x->m, x->ms, s, 1); x->mv = s->n_past; }

// ---------------- draft trees ----------------
static int dt_child(const DTree *t, int p, int tok) { for (int i = p + 1; i < t->n; i++) if (t->par[i] == p && t->tok[i] == tok) return i; return -1; }
static int dt_add(DTree *t, int p, int tok, int src) {
    int c = dt_child(t, p, tok); if (c >= 0) { t->src[c] |= src; return c; }
    if (t->n >= NORD_MAXT) return -1;
    t->tok[t->n] = tok; t->par[t->n] = p; t->src[t->n] = src; return t->n++;
}
// up to nbr distinct continuations of the longest matching suffix (most recent occurrences first, then shorter n-grams)
static int ng_multi(const int *ctx, int len, int maxng, int ngmin, int K, int nbr, int out[][NORD_MAXT], int *olen) {
    int nb = 0;
    for (int n = maxng; n >= ngmin && nb < nbr; n--) {
        if (len < n + 1) continue;
        for (int j = len - n - 1; j >= 0 && nb < nbr; j--) {
            if (memcmp(ctx + j, ctx + len - n, n * 4)) continue;
            int L = 0; for (int q = j + n; q < len && L < K; q++) out[nb][L++] = ctx[q];
            if (!L) continue;
            int dup = 0; for (int b = 0; b < nb && !dup; b++) dup = olen[b] >= L && !memcmp(out[b], out[nb], L * 4);   // a prefix of a kept one
            if (!dup) olen[nb++] = L;
        }
    }
    return nb;
}
static int draft_branch(Drafter *dm, const int *ctx, int len, const TreeCfg *c, DTree *t, int *mtp_calls) {
    MT *x = dm->self; Model *m = x->m; const int HE = x->HE, P = len - 1;
    double t0 = now_sec(); float pm = 1; int nlast = 1;
    for (int p = x->mv; p <= P; p += NORD_MAXT) {   // catch-up, as in mt_draft
        int n = P + 1 - p < NORD_MAXT ? P + 1 - p : NORD_MAXT;
        mtp_forward(m, x->ms, ctx + p, x->H + (size_t)(p - 1) * HE, n, p, x->hb, p + n > P, &pm); nlast = n;
    }
    if (nlast > 1) memmove(x->hb, x->hb + (size_t)(nlast - 1) * HE, HE * 4);
    x->mv = P + 1;
    if (mtp_calls) ++*mtp_calls;
    int par = 0, maxd = c->depth < NORD_MAXT - 2 ? c->depth : NORD_MAXT - 2;
    for (int d = 1; d <= maxd; d++) {
        int id[2]; float pr[2]; int nk = mtp_topk(m, 0, 2, id, pr);   // logits of the last MTP row
        int node = dt_add(t, par, id[0], 2); if (node < 0) break;
        if (d == maxd || pr[0] < c->pmin) {   // stop here, as the chain does; branch to the runner-up
            if (nk > 1 && pr[1] >= c->bp2) dt_add(t, par, id[1], 2);
            break;
        }
        mtp_forward(m, x->ms, &id[0], x->hb, 1, P + d, x->hb, 1, NULL);
        if (mtp_calls) ++*mtp_calls;
        par = node;
    }
    dm->t_draft += now_sec() - t0; dm->n_calls++;
    return t->n;
}
int draft_tree(Drafter *dm, const int *ctx, int len, const TreeCfg *c, DTree *t, int *mtp_calls) {
    t->n = 1; t->tok[0] = ctx[len - 1]; t->par[0] = -1; t->src[0] = 0;
    if (c->bp2 > 0 && dm) return draft_branch(dm, ctx, len, c, t, mtp_calls);
    int budget = c->budget < NORD_MAXT - 1 ? c->budget : NORD_MAXT - 1;
    if (c->ngbr > 0 && c->ngK > 0) {
        static int br[16][NORD_MAXT]; int bl[16]; int nb = ng_multi(ctx, len, c->maxng, c->ngmin, c->ngK, c->ngbr < 16 ? c->ngbr : 16, br, bl);
        for (int b = 0; b < nb; b++) { int p = 0; for (int i = 0; i < bl[b] && t->n < 1 + budget; i++) { p = dt_add(t, p, br[b][i], 1); if (p < 0) break; } }
    }
    if (!dm || c->depth <= 0 || t->n >= 1 + budget) return t->n;
    MT *x = dm->self; Model *m = x->m; const int HE = x->HE, P = len - 1;
    double t0 = now_sec();
    float pm; int nlast = 1;
    for (int p = x->mv; p <= P; p += NORD_MAXT) {   // catch-up, as in mt_draft; the last row's logits are the root's
        int n = P + 1 - p < NORD_MAXT ? P + 1 - p : NORD_MAXT;
        mtp_forward(m, x->ms, ctx + p, x->H + (size_t)(p - 1) * HE, n, p, x->hb, p + n > P, &pm); nlast = n;
    }
    if (nlast > 1) memmove(x->hb, x->hb + (size_t)(nlast - 1) * HE, HE * 4);
    x->mv = P + 1;
    // candidates: par (-1 = root), token, path prob, depth; MTP KV slot P + 1 + k for candidate k once it is run
    enum { CMAX = 64 };
    int ctok[CMAX], cpar[CMAX], cdep[CMAX], nc = 0; float cp[CMAX]; uint64_t cvis[CMAX];
    static float *hcur, *hin; if (!hcur) { hcur = malloc((size_t)NORD_MAXT * HE * 4); hin = malloc((size_t)NORD_MAXT * HE * 4); }
    memcpy(hcur, x->hb, HE * 4);
    int front[NORD_MAXT], nf = 1; front[0] = -1;   // frontier rows of hcur: candidate ids (root = -1)
    int kid[NORD_MAXT][16]; float kp[NORD_MAXT][16]; int nk[NORD_MAXT];
    const int K = c->topk < 16 ? c->topk : 16;
    nk[0] = mtp_topk(m, 0, K, kid[0], kp[0]);
    int nrun = 0;   // candidates run through the MTP (their KV slots P+1 .. P+nrun)
    if (mtp_calls) ++*mtp_calls;
    for (int d = 1; d <= c->depth; d++) {
        // children of the frontier, by path prob; keep the `width` best
        int ci0 = nc;
        for (int f = 0; f < nf; f++) {
            float pp = front[f] < 0 ? 1.f : cp[front[f]];
            for (int k = 0; k < nk[f]; k++) {
                float q = pp * kp[f][k]; if (q < c->pmin) break;
                if (nc - ci0 < c->width) { ctok[nc] = kid[f][k]; cpar[nc] = front[f]; cdep[nc] = d; cp[nc] = q; nc++; }
                else {   // replace the weakest of this level
                    int w = ci0; for (int i = ci0 + 1; i < nc; i++) if (cp[i] < cp[w]) w = i;
                    if (q > cp[w]) { ctok[w] = kid[f][k]; cpar[w] = front[f]; cp[w] = q; }
                }
                if (nc >= CMAX) break;
            }
        }
        if (nc == ci0 || d == c->depth || nc >= CMAX || nrun + (nc - ci0) > 63 || P + 1 + nrun + (nc - ci0) >= x->max_ctx) break;
        // run this level through the MTP as one tree batch: token = the candidate, hidden = its parent's MTP output
        Tree tr; int n = nc - ci0; tr.n = n; tr.pos0 = P; tr.win = P + 1; tr.slot0 = P + 1 + nrun;
        int fidx[CMAX]; for (int f = 0; f < nf; f++) if (front[f] >= 0) fidx[front[f]] = f;
        int toks[NORD_MAXT];
        for (int i = 0; i < n; i++) {
            int ci = ci0 + i, pa = cpar[ci];
            toks[i] = ctok[ci]; tr.dep[i] = d; tr.par[i] = -1;
            cvis[ci] = (pa < 0 ? 0 : cvis[pa]) | (1ull << (nrun + i));
            tr.vis[i] = cvis[ci];
            memcpy(hin + (size_t)i * HE, hcur + (size_t)(pa < 0 ? 0 : fidx[pa]) * HE, HE * 4);
        }
        x->ms->tree = &tr;
        mtp_forward(m, x->ms, toks, hin, n, P, hcur, 2, NULL);
        x->ms->tree = NULL;
        if (mtp_calls) ++*mtp_calls;
        nrun += n;
        for (int i = 0; i < n; i++) { front[i] = ci0 + i; nk[i] = mtp_topk(m, i, K, kid[i], kp[i]); }
        nf = n;
    }
    // keep the likeliest candidates (a parent is never less likely than its child, ties broken by index -> closed under parent)
    int ord[CMAX]; for (int i = 0; i < nc; i++) ord[i] = i;
    for (int i = 1; i < nc; i++) { int v = ord[i], j = i; while (j > 0 && cp[ord[j - 1]] < cp[v]) { ord[j] = ord[j - 1]; j--; } ord[j] = v; }
    int row[CMAX]; for (int i = 0; i < nc; i++) row[i] = -1;
    for (int i = 0; i < nc; i++) {   // parents come before children in ord, so appending keeps par < child
        int ci = ord[i], pr = cpar[ci] < 0 ? 0 : row[cpar[ci]]; if (pr < 0) continue;
        int r = dt_child(t, pr, ctok[ci]);
        if (r >= 0) { t->src[r] |= 2; row[ci] = r; continue; }   // merged with an n-gram node: free
        if (t->n >= 1 + budget) continue;
        row[ci] = dt_add(t, pr, ctok[ci], 2);
    }
    dm->t_draft += now_sec() - t0; dm->n_calls++;
    return t->n;
}
