// nord CLI.
//   nord -m MODEL --ref REF.bin            teacher-forced check vs llama.cpp logits (tools/ref)
//   nord -m MODEL --bench NGEN [--ref R]   greedy decode NGEN tokens after the ref prompt (or token 760), tok/s + per-op profile
// options: -t THREADS, --cpus 7,6,0,1,2,3,4,5, --ctx N, --batch N (tokens per forward for the prompt)
#define _GNU_SOURCE
#include "nord.h"
#include "draft.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
static long majflt_now(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_majflt; }
static long pswpin_now(void) { FILE *f = fopen("/proc/vmstat", "r"); char k[64]; long v, out = -1; if (!f) return -1; while (fscanf(f, "%63s %ld", k, &v) == 2) if (!strcmp(k, "pswpin")) out = v; fclose(f); return out; }
static long memavail_kb(void) { FILE *f = fopen("/proc/meminfo", "r"); char k[64], u[16]; long v, out = -1; if (!f) return -1; while (fscanf(f, "%63s %ld %15s", k, &v, u) >= 2) if (!strcmp(k, "MemAvailable:")) out = v; fclose(f); return out; }

static void noop_unit(void *c, int u, int t) { (void)c; (void)u; (void)t; }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    const char *mpath = NULL, *ref = NULL, *pfile = NULL; int nth = 8, ngen = 0, ctx = 2048, batch = 1; int cpus[64], ncpu = 0;
    int serve = 0, spec = 0, check = 0, stop = -1, maxng = 4, ngmin = 1, mtpk = 0; float pth = 0, pskip = 0; int skipped = 0; const char *sweep = NULL; const char *mtpf = NULL, *vocf = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m")) mpath = argv[++i];
        else if (!strcmp(argv[i], "--ref")) ref = argv[++i];
        else if (!strcmp(argv[i], "-t")) nth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench")) ngen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prompt")) pfile = argv[++i];     // whitespace-separated token ids
        else if (!strcmp(argv[i], "--spec")) { spec = atoi(argv[++i]); if (spec > NORD_MAXT - 1) spec = NORD_MAXT - 1; }
        else if (!strcmp(argv[i], "--maxng")) maxng = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ngmin")) ngmin = atoi(argv[++i]);   // shortest n-gram match that counts
        else if (!strcmp(argv[i], "--mtp")) mtpf = argv[++i];
        else if (!strcmp(argv[i], "--sweep")) sweep = argv[++i];
        else if (!strcmp(argv[i], "--experts")) { extern const char *nord_experts_path; nord_experts_path = argv[++i]; }
        else if (!strcmp(argv[i], "--vocab")) vocf = argv[++i];
        else if (!strcmp(argv[i], "--mtp-experts")) { extern const char *nord_mtp_experts_path; nord_mtp_experts_path = argv[++i]; }
        else if (!strcmp(argv[i], "--dense")) { extern const char *nord_dense_path; nord_dense_path = argv[++i]; }
        else if (!strcmp(argv[i], "--nvq-rank")) { extern const char *nord_nvq_rank_path; nord_nvq_rank_path = argv[++i]; }
        else if (!strcmp(argv[i], "--nvq-hot")) { extern int nord_nvq_hot; nord_nvq_hot = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--expmap")) { extern const char *nord_expmap_path; nord_expmap_path = argv[++i]; }
        else if (!strcmp(argv[i], "--mtpk")) mtpk = atoi(argv[++i]);     // MTP chain length when n-gram finds nothing
        else if (!strcmp(argv[i], "--pth")) pth = atof(argv[++i]);
        else if (!strcmp(argv[i], "--pskip")) pskip = atof(argv[++i]);  // no draft at all if the first MTP draft prob is below this      // stop the MTP chain below this draft prob
        else if (!strcmp(argv[i], "--serve")) serve = 1;            // resident chat engine, protocol on stdin/stdout (see below)
        else if (!strcmp(argv[i], "--check")) check = 1;              // also run plain greedy decode and compare
        else if (!strcmp(argv[i], "--stop")) stop = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch")) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpus")) { char *s = argv[++i]; while (*s) { cpus[ncpu++] = strtol(s, &s, 10); if (*s == ',') s++; } }
    }
    if (ncpu) nth = ncpu;
    pool_init(nth, ncpu ? cpus : NULL);
    if (getenv("POOLTEST")) {
        double t = now_sec(); for (int i = 0; i < 10000; i++) pool_run(noop_unit, NULL, 64);
        printf("pool_run(64 empty units): %.2f us\n", (now_sec() - t) / 10000 * 1e6);
        // matmul microbench: 2048 x 8192 q8x4-like via random Q8_0 data
        return 0;
    }
    if (getenv("KBENCH")) {   // single-matrix kernel throughput: KBENCH=fmt (4=IQ2XXS... see nord.h), N tokens via --batch
        int fmt = atoi(getenv("KBENCH")); int fmt_in = fmt; if (fmt == 12) fmt = NF_Q8S; if (fmt == 13) fmt = NF_Q4S; if (fmt == 15) fmt = NF_Q4T; int M = getenv("KBM") ? atoi(getenv("KBM")) : 512 * 16, K = getenv("KBK") ? atoi(getenv("KBK")) : 2048;
        size_t rb = fmt == NF_Q4S || fmt == NF_Q4T ? 140 * 8 : fmt_in == 12 ? 68 * 32 : fmt == NF_Q8S ? 260 * 8 : fmt == NF_Q2R ? 20 * 32 : fmt == NF_Q3R ? 28 * 32 : fmt == NF_IQ2XXS ? 66 * 8 : fmt == NF_IQ2XS ? 74 * 8 : fmt == NF_IQ3XXS ? 98 * 8 : fmt == NF_IQ3S ? 110 * 8 : fmt == NF_Q8X4 ? 34 * 64 : 18 * 64; rb = rb * K / 2048;
        uint8_t *d = malloc(rb * M); for (size_t i = 0; i < rb * M; i++) d[i] = (uint8_t)(i * 2654435761u >> 13);
        for (size_t r = 0; r < (size_t)M; r++) { uint16_t one = 0x2000; memcpy(d + r * rb, &one, 2); }
        Mat w = { fmt, M, K, d, NF_IS_X4(fmt) ? rb * 4 : rb };
        ActBuf b[16]; Act a = { 0 }; a.type = mat_act_type(&w); a.K = K; a.N = batch;
        float *xf = malloc(K * 4); for (int i = 0; i < K; i++) xf[i] = sinf(i);
        for (int n = 0; n < batch; n++) { b[n].q = malloc(K); b[n].d = malloc(K); b[n].s = malloc(K); b[n].f = malloc(K * 4); act_quant(a.type, xf, K, &b[n]); a.q[n] = b[n].q; a.d[n] = b[n].d; a.s[n] = b[n].s; a.f[n] = b[n].f; }
        float *y = malloc((size_t)M * 4 * batch);
        int rows = fmt == NF_Q8X4 || fmt == NF_Q4X4 ? M : M;
        mat_mul_rows(&w, &a, y, M, 1.f, 0, rows);
        double t = now_sec(); int it = getenv("KBM") ? 400 : 10; for (int i = 0; i < it; i++) mat_mul_rows(&w, &a, y, M, 1.f, 0, rows);
        t = now_sec() - t; printf("fmt %d N=%d: %.2f GB/s single thread (%.2f ms per %.1f MB)\n", fmt, batch, rb * M * it / t / 1e9, t / it * 1e3, rb * M / 1e6);
        return 0;
    }
    if (!mpath) { fprintf(stderr, "need -m\n"); return 1; }
    Model m; double t0 = now_sec();
    if (model_load(&m, mpath, true)) return 1;
    fprintf(stderr, "loaded in %.1fs, %d threads\n", now_sec() - t0, nth);
    State *st = state_new(&m, ctx);
    int ms = 0;
    if (mtpf) { if (model_load_mtp(&m, mtpf, vocf)) return 1; ms = 1; }
    nord_gpu_setup(&m);
    nord_dsp_setup(&m);
    const int V = m.n_vocab;
    float *logits = malloc((size_t)V * 4 * NORD_MAXT);

    int nref = 0, nprompt = 0, rv = 0; int *rtok = NULL; FILE *rf = NULL;
    if (ref) {
        rf = fopen(ref, "rb"); if (!rf) { perror(ref); return 1; }
        fread(&nref, 4, 1, rf); fread(&nprompt, 4, 1, rf); fread(&rv, 4, 1, rf);
        rtok = malloc(nref * 4); fread(rtok, 4, nref, rf);
    }
    if (getenv("KLDBASE")) {
        // KLDBASE=llama-perplexity --kl-divergence-base file [KLDN=chunks]: score like llama-perplexity --kl-divergence
        // (each n_ctx chunk from an empty state, second half scored): PPL, mean KLD(base||ours), same top token
        FILE *kf = fopen(getenv("KLDBASE"), "rb"); char mg[8]; uint32_t nctx; int nvb, nch;
        if (!kf || fread(mg, 1, 8, kf) != 8 || memcmp(mg, "_logits_", 8) || fread(&nctx, 4, 1, kf) != 1 || fread(&nvb, 4, 1, kf) != 1 || fread(&nch, 4, 1, kf) != 1) { fprintf(stderr, "bad KLDBASE\n"); return 1; }
        int *kt = malloc((size_t)nctx * nch * 4); if (fread(kt, 4, (size_t)nctx * nch, kf) != (size_t)nctx * nch) return 1;
        int nuse = getenv("KLDN") ? atoi(getenv("KLDN")) : nch; if (nuse > nch) nuse = nch;
        const int nv = 2 * ((nvb + 1) / 2) + 4, first = nctx / 2, nsc = nctx - 1 - first, VV = V < nvb ? V : nvb;
        uint16_t *bp0 = malloc((size_t)nv * 2); float *lb = malloc((size_t)NORD_MAXT * V * 4);   // stream: one ref row at a time
        double snll = 0, skld = 0; long same = 0, cnt = 0; double t0 = now_sec();
        for (int c = 0; c < nuse; c++) {
            state_reset(&m, st); const int *tk = kt + (size_t)c * nctx;
            for (int i = 0; i < (int)nctx - 1; i += batch) {
                int n = (int)nctx - 1 - i < batch ? (int)nctx - 1 - i : batch, want = i + n > first;
                forward(&m, st, tk + i, n, want ? lb : logits, want);
                if (!want) continue;
                for (int k = 0; k < n; k++) {
                    int pos = i + k; if (pos < first) continue;
                    if (fread(bp0, 2, nv, kf) != (size_t)nv) { fprintf(stderr, "short KLDBASE\n"); return 1; }
                    const float *lg = lb + (size_t)k * V; const uint16_t *bp = bp0; float sc, mn; memcpy(&sc, bp, 4); memcpy(&mn, bp + 2, 4); bp += 4;
                    int im = 0; float mx = lg[0]; for (int v = 1; v < VV; v++) if (lg[v] > mx) { mx = lg[v]; im = v; }
                    double se = 0; for (int v = 0; v < VV; v++) se += exp(lg[v] - mx); double lse = mx + log(se);
                    snll += lse - lg[tk[pos + 1]];
                    double kl = 0; int ib = 0; float pb = -1e30f;
                    for (int v = 0; v < VV; v++) { float plb = sc * bp[v] + mn; if (plb > pb) { pb = plb; ib = v; } if (plb > -16.f) kl += exp(plb) * (plb - (lg[v] - lse)); }
                    skld += kl; same += ib == im; cnt++;
                }
            }
            printf("chunk %3d  PPL %.4f  KLD %.5f  same top %.2f%%  (%.0f s)\n", c + 1, exp(snll / cnt), skld / cnt, 100.0 * same / cnt, now_sec() - t0); fflush(stdout);
        }
        printf("KLDSUMMARY: chunks %d  PPL %.4f  mean KLD %.5f  same top %.2f%%\n", nuse, exp(snll / cnt), skld / cnt, 100.0 * same / cnt);
        return 0;
    }
    if (ref && !ngen) {
        // teacher forcing: feed ref tokens one at a time, compare logits at every position
        float *rl = malloc((size_t)rv * 4); int match = 0, gen_match = 0, gen_n = 0; double worst = 0, sum_rel = 0, sum_kl = 0;
        if (getenv("REFN") && atoi(getenv("REFN")) < nref) nref = atoi(getenv("REFN"));
        int refb = getenv("REFB") ? atoi(getenv("REFB")) : 1; if (refb < 1) refb = 1; if (refb > NORD_MAXT) refb = NORD_MAXT;
        float *lbuf = refb > 1 ? malloc((size_t)refb * V * 4) : NULL;   // REFB=n: score n tokens per forward (batched path)
        for (int i = 0; i < nref; i++) {
            if (refb == 1) forward(&m, st, &rtok[i], 1, logits, false);
            else { int k = i % refb; if (!k) { int n = nref - i < refb ? nref - i : refb; forward(&m, st, &rtok[i], n, lbuf, true); }
                   memcpy(logits, lbuf + (size_t)k * V, (size_t)V * 4); }
            fread(rl, 4, rv, rf);
            int a = argmax(logits, V), b = argmax(rl, rv);
            double md = 0, mx = 0, num = 0, den = 0;
            for (int j = 0; j < V; j++) { double d = fabs(logits[j] - rl[j]); if (d > md) md = d; if (fabs(rl[j]) > mx) mx = fabs(rl[j]); num += d * d; den += (double)rl[j] * rl[j]; }
            // KL(ref || ours)
            double mr = -1e30, mo = -1e30; for (int j = 0; j < V; j++) { if (rl[j] > mr) mr = rl[j]; if (logits[j] > mo) mo = logits[j]; }
            double zr = 0, zo = 0; for (int j = 0; j < V; j++) { zr += exp(rl[j] - mr); zo += exp(logits[j] - mo); }
            double kl = 0; for (int j = 0; j < V; j++) { double pr = exp(rl[j] - mr) / zr; if (pr > 1e-12) kl += pr * ((rl[j] - mr - log(zr)) - (logits[j] - mo - log(zo))); }
            double rel = sqrt(num / den); sum_rel += rel; sum_kl += kl; if (md > worst) worst = md;
            match += a == b;
            if (i >= nprompt - 1 && i + 1 < nref) { gen_n++; gen_match += a == rtok[i + 1]; }
            printf("pos %3d tok %6d  top1 ours %6d ref %6d %s  maxdiff %.3f  rel_rms %.4f  KL %.5f\n", i, rtok[i], a, b, a == b ? "ok" : "MISMATCH", md, rel, kl);
        }
        printf("SUMMARY: top1 agree %d/%d, greedy-continuation tokens matching ref %d/%d, mean rel_rms %.4f, mean KL %.5f, worst maxdiff %.3f\n",
               match, nref, gen_match, gen_n, sum_rel / nref, sum_kl / nref, worst);
        return 0;
    }
    if (getenv("NBENCH")) {   // cost of one forward vs N (verification width)
        int toks[96]; for (int i = 0; i < 96; i++) toks[i] = 760 + 37 * i;
        if (pfile) { FILE *pf = fopen(pfile, "r"); for (int i = 0; pf && i < 96 && fscanf(pf, "%d", &toks[i]) == 1; i++); if (pf) fclose(pf); }
        extern double nord_uexp, nord_ffn_calls;
        int bs[16] = { 1, 2, 3, 4, 8, 16 }, nbs = 6;
        if (getenv("NBN")) { nbs = 0; for (char *s = getenv("NBN"); *s && nbs < 16; ) { bs[nbs++] = strtol(s, &s, 10); if (*s == ',') s++; } }
        for (int r = 0; r < 2; r++)
            for (int bi = 0; bi < nbs; bi++) {
                int b = bs[bi]; if (b > NORD_MAXT) break; state_reset(&m, st);
                memset(prof_t, 0, sizeof prof_t); memset(prof_bytes, 0, sizeof prof_bytes); nord_uexp = nord_ffn_calls = 0; { extern double nord_gdn_sub[4]; memset(nord_gdn_sub, 0, sizeof(double) * 4); }
                double t = now_sec(); int nf = 0;
                for (int i = 0; i + b <= (b > 16 ? 96 : 48); i += b, nf++) forward(&m, st, toks + i, b, logits, b > 1);
                t = now_sec() - t;
                if (r) {
                    printf("N=%2d: %.1f ms per forward, %.1f ms per token, %.1f distinct experts/layer |", b, 1e3 * t / nf, 1e3 * t / (nf * b), nord_uexp / nord_ffn_calls);
                    for (int i = 0; i < P_COUNT; i++) if (prof_t[i] > 0) printf(" %s %.1f/%.0fMB", prof_names[i], 1e3 * prof_t[i] / nf, prof_bytes[i] / nf / 1e6);
                    { extern double nord_gdn_sub[4]; printf(" | gdn: conv %.1f rec %.1f norm %.1f", 1e3 * nord_gdn_sub[0] / nf, 1e3 * nord_gdn_sub[1] / nf, 1e3 * nord_gdn_sub[2] / nf); }
                    printf("\n");
                    nord_dsp_report();
                }
            }
        return 0;
    }
    if (serve) {
        // Resident mode for nordchat. stdin: "G <max_new> <n> <id_1> ... <id_n>" (whole conversation). stdout, one flushed line
        // each: "R <n_vocab>" once after load; "P <n_prompt> <n_reused> <prefill_s>"; "T <ids>" per verify pass (the tokens
        // that pass committed); "D <n_gen> <decode_s> <passes> <drafted> <accepted>". Drafting: first --sweep config
        // "K:mtpk:ngmin:pskip:pth" (default MTP-2 at pth 0.8). If the new request starts with the previous context, only
        // the tail is prefilled; otherwise the target and the MTP drafter go back to the empty state.
        static int ctxt[16384], in[16384]; static char line[1 << 18]; int len = 0;   // state holds ctxt[0..len-1); ctxt[len-1] pending
        int K = 0, mk = 2, ng = 3; float pk = 0, pt = 0.8f;
        if (sweep) sscanf(sweep, "%d:%d:%d:%f:%f", &K, &mk, &ng, &pk, &pt);
        if (K > NORD_MAXT - 1) K = NORD_MAXT - 1; if (mk > NORD_MAXT - 1) mk = NORD_MAXT - 1;
        Drafter *dm = ms ? drafter_mtp(&m, ctx, mk, pt, pk) : NULL, *dn = drafter_ngram(maxng, ng);
        enum { SNAPMAX = 2048 }; static int snap_tok[SNAPMAX]; int snap_len = 0; State *snap = NULL; void *msnap = NULL;
        int lim = ctx - NORD_MAXT - 1; if (lim > 16000) lim = 16000;
        printf("R %d\n", V); fflush(stdout);
        while (fgets(line, sizeof line, stdin)) {
            int max, n, off; if (sscanf(line, "G %d %d%n", &max, &n, &off) != 2 || n < 1) continue;
            if (n > lim) { printf("E context too long (%d > %d tokens)\n", n, lim); printf("D 0 0 0 0 0\n"); fflush(stdout); continue; }
            char *s = line + off; for (int i = 0; i < n; i++) in[i] = strtol(s, &s, 10);
            if (max > lim - n) max = lim - n; if (max < 1) max = 1;
            int keep = (len && n > len - 1 && !memcmp(in, ctxt, (size_t)(len - 1) * 4)) ? len - 1 : 0;
            {   // drafting config may be changed between requests: DRAFTCFG file "K:mtpk:ngmin:pskip:pth"
                FILE *cf = fopen(getenv("NORD_DRAFTCFG") ? getenv("NORD_DRAFTCFG") : "/data/local/tmp/chat/draft.cfg", "r");
                if (cf) { if (fscanf(cf, "%d:%d:%d:%f:%f", &K, &mk, &ng, &pk, &pt) >= 2) { if (K > NORD_MAXT - 1) K = NORD_MAXT - 1; if (mk > NORD_MAXT - 1) mk = NORD_MAXT - 1;
                          if (dm) drafter_mtp_set(dm, mk, pt, pk); free(dn->self); free(dn); dn = drafter_ngram(maxng, ng); } fclose(cf); }
            }
            if (!keep) {
                state_reset(&m, st); if (dm) drafter_mtp_clear(dm);
                if (snap_len && n > snap_len && !memcmp(in, snap_tok, (size_t)snap_len * 4)) {   // same system prompt as a cached one
                    state_copy_prefix(&m, st, snap, 0); if (dm) drafter_mtp_restore(dm, msnap); keep = snap_len;
                }
            }
            // first message of a conversation: cache the state at the end of the system turn (first <|im_end|> + newline)
            int sp = 0;
            if (!keep && stop >= 0) { for (int i = 0; i < n && i < SNAPMAX - 1; i++) if (in[i] == stop) { sp = i + 1 + (i + 1 < n && in[i + 1] == 198); break; } if (sp >= n) sp = 0; }
            double tp = now_sec();
            for (int i = keep; i < n; ) {
                int b = n - i < batch ? n - i : batch; if (sp > i && sp < i + b) b = sp - i;
                forward(&m, st, in + i, b, logits, false);
                if (dm) dm->observe(dm, in + i, st->h_out, i, b);
                i += b;
                if (sp && i == sp) {
                    if (!snap) snap = state_new(&m, SNAPMAX);
                    state_copy_prefix(&m, snap, st, 0);
                    if (dm) { drafter_mtp_prefill(dm, in, sp); msnap = drafter_mtp_save(dm, msnap, SNAPMAX); }
                    memcpy(snap_tok, in, (size_t)sp * 4); snap_len = sp;
                }
            }
            if (dm) drafter_mtp_prefill(dm, in, n);
            memcpy(ctxt, in, (size_t)n * 4); len = n;
            printf("P %d %d %.2f\n", n, keep, now_sec() - tp); fflush(stdout);
            int tok = argmax(logits, V), ngot = 1, passes = 0, drafted = 0, accepted = 0;
            ctxt[len++] = tok; printf("T %d\n", tok); fflush(stdout);
            double tg = now_sec();
            while (ngot < max && tok != stop) {
                int draft[NORD_MAXT], nd = 0;
                if (K > 0) nd = dn->draft(dn, ctxt, len, K, draft);
                if (!nd && dm && mk > 0) nd = dm->draft(dm, ctxt, len, mk, draft);
                if (nd > max - ngot) nd = max - ngot;
                int vin[NORD_MAXT]; vin[0] = tok; for (int i = 0; i < nd; i++) vin[i + 1] = draft[i];
                int P0 = len - 1; passes++;
                st->spec = nd > 0; forward(&m, st, vin, nd + 1, logits, nd > 0); st->spec = 0;
                int a = 0;
                for (int i = 0; i <= nd; i++) {
                    int p = argmax(logits + (size_t)i * V, V); a = i + 1;
                    ctxt[len++] = p; ngot++; tok = p;
                    if (i < nd && p == draft[i]) { accepted++; if (p == stop || ngot >= max) break; continue; }
                    break;
                }
                drafted += nd;
                if (dm) dm->observe(dm, ctxt + P0, st->h_out, P0, a);
                if (nd) spec_commit(&m, st, a);
                printf("T"); for (int i = len - a; i < len; i++) printf(" %d", ctxt[i]); printf("\n"); fflush(stdout);
            }
            printf("D %d %.2f %d %d %d\n", ngot, now_sec() - tg, passes, drafted, accepted); fflush(stdout);
        }
        return 0;
    }
    if (getenv("TREETEST") && pfile) {   // exactness unit test: tree rows on the true path vs plain one-token decode, bitwise
        static int pr[8192]; int np = 0; FILE *f = fopen(pfile, "r"); while (np < 8192 && fscanf(f, "%d", &pr[np]) == 1) np++; fclose(f);
        for (int i = 0; i < np; i += batch) { int n = np - i < batch ? np - i : batch; forward(&m, st, pr + i, n, logits, false); }
        State *s0 = state_new(&m, ctx); state_copy(&m, s0, st, 0);
        enum { L = 7 }; int g[L + 1]; float *ref = malloc((size_t)(L + 1) * V * 4);
        g[0] = argmax(logits, V);
        for (int i = 0; i < L; i++) { forward(&m, st, &g[i], 1, ref + (size_t)i * V, false); g[i + 1] = argmax(ref + (size_t)i * V, V); }
        printf("greedy:"); for (int i = 0; i <= L; i++) printf(" %d", g[i]); printf("\n");
        #define CMP(lbl, row, r) do { double md = 0; const float *a_ = logits + (size_t)(row) * V, *b_ = ref + (size_t)(r) * V; \
            for (int j = 0; j < V; j++) { double d = fabs(a_[j] - b_[j]); if (d > md) md = d; } \
            printf("  %s row %d vs plain step %d: max|diff| %.3g argmax %d/%d\n", lbl, row, r, md, argmax(a_, V), argmax(b_, V)); } while (0)
        // A: chain spec of the true tokens
        state_copy(&m, st, s0, 0); st->spec = 1; forward(&m, st, g, 5, logits, true); st->spec = 0;
        for (int i = 0; i < 5; i++) CMP("chain", i, i);
        spec_commit(&m, st, 5); forward(&m, st, &g[5], 1, logits, false); CMP("chain+commit", 0, 5);
        // A2: chain of 8 rows; tree with the path first (rows 0..4) and distractors after; a 2-row tree
        state_copy(&m, st, s0, 0); st->spec = 1; forward(&m, st, g, 8, logits, true); st->spec = 0;
        for (int i = 0; i < 7; i++) CMP("chain8", i, i);
        { state_copy(&m, st, s0, 0); int t3[] = { g[0], g[1], g[2], g[3], g[4], 11, 22, 33 }; Tree u; u.n = 8;
          int p3[] = { -1, 0, 1, 2, 3, 0, 1, 5 }; for (int i = 0; i < 8; i++) u.par[i] = p3[i]; tree_finish(&u, st->n_past);
          st->spec = 1; st->tree = &u; forward(&m, st, t3, 8, logits, true); st->spec = 0; st->tree = NULL;
          for (int i = 0; i < 5; i++) CMP("treeP", i, i); }
        { state_copy(&m, st, s0, 0); int t3[] = { g[0], 11, g[1] }; Tree u; u.n = 3;
          int p3[] = { -1, 0, 0 }; for (int i = 0; i < 3; i++) u.par[i] = p3[i]; tree_finish(&u, st->n_past);
          st->spec = 1; st->tree = &u; forward(&m, st, t3, 3, logits, true); st->spec = 0; st->tree = NULL;
          CMP("tree3", 0, 0); CMP("tree3", 2, 1); }
        if (getenv("TREEQUICK")) return 0;
        // B: tree with distractors interleaved; path rows 0,2,4,6,8
        int tt[] = { g[0], 11, g[1], 22, g[2], 33, g[3], 44, g[4], 55 }, pp[] = { -1, 0, 0, 1, 2, 2, 4, 3, 6, 8 };
        int path[] = { 0, 2, 4, 6, 8 };
        for (int variant = 0; variant < 2; variant++) {
            state_copy(&m, st, s0, 0);
            Tree tr; tr.n = 10; for (int i = 0; i < 10; i++) tr.par[i] = pp[i]; tree_finish(&tr, st->n_past);
            st->spec = 1; st->tree = &tr; forward(&m, st, tt, 10, logits, true); st->spec = 0;
            for (int i = 0; i < 5; i++) CMP("tree", path[i], i);
            spec_commit_tree(&m, st, path, 5);
            forward(&m, st, &g[5], 1, logits, false); CMP("tree+commit", 0, 5);
            forward(&m, st, &g[6], 1, logits, false); CMP("tree+commit", 0, 6);
            // variant 1: second round after a chain-free tree commit (pending replay path)
            if (variant == 0) { tt[1] = 777; }
        }
        // C: tree commit then another tree pass (pending rows replayed under a tree)
        state_copy(&m, st, s0, 0);
        { Tree tr; tr.n = 10; for (int i = 0; i < 10; i++) tr.par[i] = pp[i]; tree_finish(&tr, st->n_past);
          st->spec = 1; st->tree = &tr; forward(&m, st, tt, 10, logits, true); st->spec = 0; spec_commit_tree(&m, st, path, 5);
          int t2[] = { g[5], 99, g[6], 98 }; Tree u; u.n = 4; u.par[0] = -1; u.par[1] = 0; u.par[2] = 0; u.par[3] = 1; tree_finish(&u, st->n_past);
          st->spec = 1; st->tree = &u; forward(&m, st, t2, 4, logits, true); st->spec = 0;
          CMP("tree2", 0, 5); CMP("tree2", 2, 6); }
        return 0;
    }
    if (ngen && pfile) {
      // --prompt a.txt,b.txt,...: run the bench on each prompt in turn (one model load); state is reset between prompts
      static char plist[8192]; snprintf(plist, sizeof plist, "%s", pfile); char *psave = NULL; int pfirst = 1;
      for (char *pf1 = strtok_r(plist, ",", &psave); pf1; pf1 = strtok_r(NULL, ",", &psave)) {
        pfile = pf1; if (!pfirst) state_reset(&m, st); pfirst = 0;
        if (strchr(plist, ',') || psave) printf("== %s\n", pfile);
        static int ctxt[16384]; int np = 0;
        FILE *f = fopen(pfile, "r"); if (!f) { perror(pfile); return 1; }
        while (np < 8192 && fscanf(f, "%d", &ctxt[np]) == 1) np++;
        fclose(f);
        // configs "K:mtpk:ngmin:pskip:pth", comma separated; K = n-gram draft length (0 = off), mtpk = MTP chain when
        // the n-gram finds nothing (0 = off). The first config is the reference (use 0:0 for plain decode).
        char cfgs[512]; snprintf(cfgs, sizeof cfgs, "%s", sweep ? sweep : "0:0");
        // tree configs: "Tbudget:depth:width:topk:pmin:ngbr:ngK" (tree verification, n-gram branches + MTP top-k tree)
        int CK[32], CM[32], CN[32], nc = 0; float CP[32], CT[32]; TreeCfg TC[32]; int IST[32] = { 0 };
        for (char *tk = strtok(cfgs, ","); tk && nc < 32; tk = strtok(NULL, ",")) {
            if (tk[0] == 'B') {   // "Bchain:pth:p2min": MTP chain (stop after a draft under pth) + top-2 sibling at the stop
                TreeCfg c = { NORD_MAXT - 1, 7, 1, 2, 0.8f, 0, 0, maxng, ngmin, 0.05f };
                sscanf(tk + 1, "%d:%f:%f", &c.depth, &c.pmin, &c.bp2);
                TC[nc] = c; IST[nc] = 1; CK[nc] = CM[nc] = 0; CN[nc] = ngmin; CP[nc] = CT[nc] = 0; nc++; continue;
            }
            if (tk[0] == 'T') {
                TreeCfg c = { 15, 6, 4, 4, 0.f, 0, 0, maxng, ngmin, 0.f };
                sscanf(tk + 1, "%d:%d:%d:%d:%f:%d:%d", &c.budget, &c.depth, &c.width, &c.topk, &c.pmin, &c.ngbr, &c.ngK);
                if (c.budget > NORD_MAXT - 1) c.budget = NORD_MAXT - 1;
                TC[nc] = c; IST[nc] = 1; CK[nc] = CM[nc] = 0; CN[nc] = ngmin; CP[nc] = CT[nc] = 0; nc++; continue;
            }
            CK[nc] = 0; CM[nc] = 0; CN[nc] = ngmin; CP[nc] = pskip; CT[nc] = pth; sscanf(tk, "%d:%d:%d:%f:%f", &CK[nc], &CM[nc], &CN[nc], &CP[nc], &CT[nc]); if (CK[nc] > NORD_MAXT - 1) CK[nc] = NORD_MAXT - 1; if (CM[nc] > NORD_MAXT - 1) CM[nc] = NORD_MAXT - 1; nc++; }
        Drafter *dm = ms ? drafter_mtp(&m, ctx, 1, 0, 0) : NULL;
        long mf0 = majflt_now(), sw0 = pswpin_now(); extern int nord_rl_pause; nord_rl_pause = getenv("NORD_ROUTELOG_DEC") != NULL;
        double tp = now_sec();
        for (int i = 0; i < np; i += batch) {
            int n = np - i < batch ? np - i : batch; forward(&m, st, ctxt + i, n, logits, false);
            if (dm) dm->observe(dm, ctxt + i, st->h_out, i, n);
        }
        if (dm) drafter_mtp_prefill(dm, ctxt, np);
        tp = now_sec() - tp; nord_rl_pause = 0;
        { size_t lk = nord_lock_anon(); if (lk) fprintf(stderr, "mlocked %.2f GB anonymous\n", lk / 1e9); }
        int tok0 = argmax(logits, V);
        printf("prompt %d tokens prefill %.2fs (%.2f tok/s, batch %d)%s | majflt %ld pswpin %ld MemAvailable %ld MB\n", np, tp, np / tp, batch, dm ? " incl. MTP catch-up" : "", majflt_now() - mf0, pswpin_now() - sw0, memavail_kb() / 1024);
        State *st0 = state_new(&m, ctx); state_copy(&m, st0, st, 0);
        if (dm) dm->reset(dm);   // first call snapshots
        static int base[8192]; int nbase = 0; double tbase = 0;
        for (int ci = 0; ci < nc; ci++) {
            int K = CK[ci], mtpk = CM[ci];
            Drafter *dn = drafter_ngram(maxng, CN[ci]);
            state_copy(&m, st, st0, 0);
            if (dm) { dm->reset(dm); drafter_mtp_set(dm, mtpk, CT[ci], CP[ci]); dm->t_draft = 0; dm->n_calls = 0; }
            int len = np, tok = tok0; ctxt[len++] = tok; int ngot = 1, passes = 0, drafted = 0, accepted = 0, nmtp = 0, accmtp = 0, dmtp = 0;
            int dep[NORD_MAXT] = { 0 }, depn[NORD_MAXT] = { 0 }, nh[NORD_MAXT + 1] = { 0 }, dsteps = 0;   // nh: passes by width N; dsteps: MTP draft steps
            long mf1 = majflt_now(), sw1 = pswpin_now(); extern long nord_cold_hits; long ch1 = nord_cold_hits;
            double tg = now_sec();
            if (IST[ci]) {   // tree verification
                long rows = 0; int mcalls = 0, hist[NORD_MAXT + 1] = { 0 }, ngacc = 0, mtpacc = 0;
                while (ngot < ngen && tok != stop) {
                    DTree T; draft_tree(dm, ctxt, len, &TC[ci], &T, &mcalls);
                    int P0 = len - 1; passes++; rows += T.n; drafted += T.n - 1;
                    Tree tr; tr.n = T.n; for (int i = 0; i < T.n; i++) tr.par[i] = T.par[i];
                    tree_finish(&tr, st->n_past);
                    st->spec = T.n > 1; st->tree = T.n > 1 ? &tr : NULL;
                    forward(&m, st, T.tok, T.n, logits, T.n > 1);
                    int path[NORD_MAXT], a = 0, cur = 0;
                    for (;;) {   // follow the target's argmax down the tree
                        path[a++] = cur;
                        int p = argmax(logits + (size_t)cur * V, V);
                        ctxt[len++] = p; ngot++; tok = p;
                        int c = -1; for (int i = cur + 1; i < T.n; i++) if (T.par[i] == cur && T.tok[i] == p) { c = i; break; }
                        if (c < 0 || p == stop || ngot >= ngen) break;
                        accepted++; ngacc += (T.src[c] & 1) != 0; mtpacc += (T.src[c] & 2) != 0; cur = c;
                    }
                    hist[a]++;
                    if (T.n > 1) spec_commit_tree(&m, st, path, a); else st->tree = NULL;
                    st->spec = 0;
                    if (dm) dm->observe(dm, ctxt + P0, st->h_out, P0, a);
                }
                tg = now_sec() - tg;
                printf("[tree B=%d D=%d W=%d k=%d pmin=%.2f ng=%dx%d] %d tok in %.2fs = %.2f tok/s | %d passes, %.2f tok/pass | %.1f rows/pass, %.2f MTP calls/pass | accepted %d (ngram %d, mtp %d) | tok/pass hist:",
                       TC[ci].budget, TC[ci].depth, TC[ci].width, TC[ci].topk, TC[ci].pmin, TC[ci].ngbr, TC[ci].ngK, ngot, tg, ngot / tg, passes, (double)ngot / passes,
                       (double)rows / passes, (double)mcalls / passes, accepted, ngacc, mtpacc);
                for (int i = 1; i <= NORD_MAXT; i++) if (hist[i]) printf(" %d:%d", i, hist[i]);
                printf("\n");
                int fd = -1; for (int i = 0; i < (nbase < ngot ? nbase : ngot); i++) if (base[i] != ctxt[np + i]) { fd = i; break; }
                if (ci) printf("    identical to first config: %s (first diff %d), speedup %.2fx\n", fd < 0 && nbase == ngot ? "YES" : "NO", fd, (tbase / nbase) / (tg / ngot));
                if (getenv("SHOWTOK")) { printf("    tokens:"); for (int i = 0; i < ngot; i++) printf(" %d", ctxt[np + i]); printf("\n"); }
                fflush(stdout);
                free(dn->self); free(dn);
                continue;
            }
            while (ngot < ngen && tok != stop) {
                int draft[NORD_MAXT], nd = 0, from_mtp = 0;
                if (K > 0) nd = dn->draft(dn, ctxt, len, K, draft);
                if (!nd && dm && mtpk > 0) { nd = dm->draft(dm, ctxt, len, mtpk, draft); from_mtp = nd > 0; }
                if (nd > ngen - ngot) nd = ngen - ngot;
                int in[NORD_MAXT]; in[0] = tok; for (int i = 0; i < nd; i++) in[i + 1] = draft[i];
                int P0 = len - 1; passes++; nh[nd + 1]++; if (from_mtp) dsteps += nd;
                st->spec = nd > 0;
                forward(&m, st, in, nd + 1, logits, nd > 0);
                st->spec = 0;
                int a = 0;
                for (int i = 0; i <= nd; i++) {
                    int p = argmax(logits + (size_t)i * V, V); a = i + 1;
                    ctxt[len++] = p; ngot++; tok = p;
                    if (i < nd && p == draft[i]) { accepted++; if (p == stop || ngot >= ngen) break; continue; }
                    break;
                }
                drafted += nd;
                for (int i = 0; i < nd; i++) { depn[i]++; dep[i] += i < a - 1; }
                if (from_mtp) { nmtp++; dmtp += nd; accmtp += a - 1; }
                if (dm) dm->observe(dm, ctxt + P0, st->h_out, P0, a);
                if (nd) spec_commit(&m, st, a);
            }
            tg = now_sec() - tg;
            printf("[K=%d mtp=%d ngmin=%d pskip=%.2f pth=%.2f] %d tok in %.2fs = %.2f tok/s | %d passes, %.2f tok/pass | drafted %d accepted %d (%.0f%%)",
                   K, mtpk, CN[ci], CP[ci], CT[ci], ngot, tg, ngot / tg, passes, (double)ngot / passes, drafted, accepted, drafted ? 100.0 * accepted / drafted : 0);
            if (dm && dm->n_calls) printf(" | mtp: %d drafts, accepted %d/%d, %.1f ms per draft call", nmtp, accmtp, dmtp, 1e3 * dm->t_draft / dm->n_calls);
            { long mf = majflt_now() - mf1, sw = pswpin_now() - sw1; printf(" | majflt %ld (%.1f/tok) pswpin %ld (%.1f/tok) avail %ld MB", mf, (double)mf / ngot, sw, (double)sw / ngot, memavail_kb() / 1024);
              printf(" | cold experts %.2f/tok", (double)(nord_cold_hits - ch1) / ngot); }
            printf(" | Nhist"); for (int i = 1; i <= NORD_MAXT; i++) if (nh[i]) printf(" %d:%d", i, nh[i]); printf(" dsteps %d", dsteps);
            printf(" | accepted by depth:"); for (int i = 0; i < NORD_MAXT && depn[i]; i++) printf(" %d/%d", dep[i], depn[i]);
            printf("\n");
            if (ci == 0) { nbase = ngot; memcpy(base, ctxt + np, ngot * 4); tbase = tg; }
            else {
                int fd = -1; for (int i = 0; i < (nbase < ngot ? nbase : ngot); i++) if (base[i] != ctxt[np + i]) { fd = i; break; }
                printf("    identical to first config: %s (first diff %d), speedup %.2fx\n", fd < 0 && nbase == ngot ? "YES" : "NO", fd, (tbase / nbase) / (tg / ngot));
            }
            if (ci == 0 || getenv("SHOWTOK")) { printf("    tokens:"); for (int i = 0; i < ngot; i++) printf(" %d", ctxt[np + i]); printf("\n"); }
            fflush(stdout);
        }
      }
        return 0;
    }
    if (ngen) {
        int prompt[4096], np = 0;
        if (ref) { for (int i = 0; i < nprompt; i++) prompt[np++] = rtok[i]; } else prompt[np++] = 760;
        double tp = now_sec();
        for (int i = 0; i < np; i += batch) {
            int n = np - i < batch ? np - i : batch;
            forward(&m, st, prompt + i, n, logits, false);
        }
        tp = now_sec() - tp;
        int tok = argmax(logits, V);
        memset(prof_t, 0, sizeof prof_t); memset(prof_bytes, 0, sizeof prof_bytes);
        int out[4096], no = 0; out[no++] = tok;
        double tg = now_sec();
        for (int i = 0; i < ngen; i++) {
            forward(&m, st, &tok, 1, logits, false);
            tok = argmax(logits, V); out[no++] = tok;
        }
        tg = now_sec() - tg;
        printf("prompt %d tokens in %.2fs (%.2f tok/s, batch %d)\n", np, tp, np / tp, batch);
        printf("decode %d tokens in %.2fs: %.2f tok/s\n", ngen, tg, ngen / tg);
        printf("tokens:"); for (int i = 0; i < no; i++) printf(" %d", out[i]); printf("\n");
        if (ref) { int ok = 0, n = 0; for (int i = 0; i < no && nprompt + i < nref; i++, n++) ok += out[i] == rtok[nprompt + i]; printf("greedy tokens matching ref: %d/%d\n", ok, n); }
        double tot = 0, totb = 0; for (int i = 0; i < P_COUNT; i++) { tot += prof_t[i]; totb += prof_bytes[i]; }
        printf("per token: %.1f ms, weights read %.1f MB -> %.2f GB/s effective\n", 1e3 * tg / ngen, totb / ngen / 1e6, totb / tg / 1e9);
        for (int i = 0; i < P_COUNT; i++)
            if (prof_t[i] > 0) printf("  %-12s %7.2f ms/tok %5.1f%%  %7.1f MB/tok  %6.2f GB/s\n", prof_names[i], 1e3 * prof_t[i] / ngen,
                                      100 * prof_t[i] / tot, prof_bytes[i] / ngen / 1e6, prof_t[i] > 0 ? prof_bytes[i] / prof_t[i] / 1e9 : 0);
    }
    return 0;
}
