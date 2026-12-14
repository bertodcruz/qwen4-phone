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
