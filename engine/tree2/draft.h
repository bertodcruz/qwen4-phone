// Pluggable drafters for speculative decoding.
// The decode loop owns the target; a drafter only sees (a) the target's final hidden rows (the hc-wide residual before the
// head mixer, hc*n_embd floats per position) for every position the target has committed, and (b) the token context.
#pragma once
#include "nord.h"

typedef struct Drafter Drafter;
struct Drafter {
    // target committed positions pos0..pos0+n-1 (tokens[i] at pos0+i) with final hidden rows h[i]
    void (*observe)(Drafter *d, const int *tokens, const float *h, int pos0, int n);
    // ctx[0..len) is the context; ctx[len-1] is the newest token (not yet run through the target).
    // Write up to K draft tokens that follow it; return how many.
    int  (*draft)(Drafter *d, const int *ctx, int len, int K, int *out);
    void (*reset)(Drafter *d);   // back to the state right after the prompt (for benchmark sweeps)
    void *self;
    double t_draft; int n_calls;
};

Drafter *drafter_ngram(int maxng, int ngmin);
// MTP head (model_load_mtp must have been called). chain = tokens per draft; pth = keep chaining while draft prob >= pth;
// pskip = draft nothing if the first draft prob is below it.
Drafter *drafter_mtp(Model *m, int max_ctx, int chain, float pth, float pskip);
// first drafter that returns something wins
Drafter *drafter_chain(Drafter *a, Drafter *b);
void drafter_mtp_set(Drafter *d, int chain, float pth, float pskip);
void drafter_mtp_prefill(Drafter *d, const int *ctx, int np);
void drafter_mtp_clear(Drafter *d);   // back to the empty context (serve mode, no shared prefix)
void *drafter_mtp_save(Drafter *d, void *snap, int max_ctx);   // snapshot MTP KV up to its catch-up position
void drafter_mtp_restore(Drafter *d, void *snap);

// ---------------- draft trees (tree verification, see tree/README.md) ----------------
// Row 0 is the pending token (the root); par[i] < i. src: 1 = n-gram, 2 = MTP, 3 = both.
typedef struct { int n; int tok[NORD_MAXT], par[NORD_MAXT], src[NORD_MAXT]; } DTree;
typedef struct {
    int budget;            // draft nodes (excluding the root), <= NORD_MAXT - 1
    int depth, width, topk;// MTP expansion: depth levels, the `width` likeliest nodes expanded per level, top-k children each
    float pmin;            // drop MTP nodes whose path probability (product of draft probs) is below this
    int ngbr, ngK;         // n-gram: up to ngbr distinct continuations of up to ngK tokens (0 = off)
    int maxng, ngmin;
    float bp2;             // branch mode (> 0): MTP chain of `depth` stopping after a draft under p `pmin`, plus the top-2 at
                           // the stop as a sibling leaf when its prob >= bp2 (no extra MTP call)
} TreeCfg;
// n-gram branches first, then MTP nodes by path probability (EAGLE-2 style). dm may be NULL. Returns rows (>= 1).
int draft_tree(Drafter *dm, const int *ctx, int len, const TreeCfg *c, DTree *t, int *mtp_calls);
