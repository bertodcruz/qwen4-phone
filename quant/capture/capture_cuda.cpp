// Capture, for every MoE layer, the routed-expert input x (fp16), top-k expert ids and their gate weights
// while llama.cpp runs a text file in independent n_ctx chunks (same chunking as llama-perplexity).
// usage: capture MODEL.gguf TEXT OUTDIR n_ctx max_chunks threads
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>

struct Cap {
    int n_layer = 0;
    std::map<int, int> mixed_seen;                 // per layer: count of hc_mixed this ubatch
    std::map<int, std::vector<float>> x, w;        // per layer
    std::map<int, std::vector<int32_t>> ids;
    std::vector<uint8_t> buf;
};

static int layer_of(const char *name, const char *prefix) {
    size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) return -1;
    const char *p = name + n;
    if (*p != '-') return -2;                       // e.g. ffn_moe_weights_norm-3 handled by caller
    return atoi(p + 1);
}

static bool cb(struct ggml_tensor *t, bool ask, void *ud) {
    Cap *c = (Cap *)ud;
    const char *nm = t->name;
    bool is_mixed = strncmp(nm, "hc_mixed-", 9) == 0;
    bool is_topk = strncmp(nm, "ffn_moe_topk-", 13) == 0;
    bool is_w = strncmp(nm, "ffn_moe_weights", 15) == 0;
    if (ask) return is_mixed || is_topk || is_w;
    const char *dash = strrchr(nm, '-'); if (!dash) return true;
    int il = atoi(dash + 1);
    size_t nb = ggml_nbytes(t);
    c->buf.resize(nb);
    ggml_backend_tensor_get(t, c->buf.data(), 0, nb);
    if (is_mixed) {
        int k = c->mixed_seen[il]++;
        if (k != 1) return true;                    // first = attention input, second = FFN input
        if (t->type != GGML_TYPE_F32) { fprintf(stderr, "hc_mixed not f32\n"); exit(1); }
        c->x[il].assign((float *)c->buf.data(), (float *)c->buf.data() + nb / 4);
    } else if (is_topk) {
        // [n_expert_used, T] i32 (may be a view with stride: copy row-wise)
        int64_t ne0 = t->ne[0], ne1 = t->ne[1];
        std::vector<int32_t> v(ne0 * ne1);
        for (int64_t j = 0; j < ne1; j++) memcpy(&v[j * ne0], c->buf.data() + j * t->nb[1], ne0 * 4);
        c->ids[il] = v;
    } else if (is_w) {
        // last weights tensor seen for the layer = the one applied; shape [1, k, T] or [k, T]
        int64_t k = t->ne[0] == 1 ? t->ne[1] : t->ne[0];
        int64_t T = t->ne[0] == 1 ? t->ne[2] : t->ne[1];
        size_t rs = t->ne[0] == 1 ? t->nb[2] : t->nb[1], es = t->ne[0] == 1 ? t->nb[1] : t->nb[0];
        std::vector<float> v(k * T);
        for (int64_t j = 0; j < T; j++) for (int64_t i = 0; i < k; i++) memcpy(&v[j * k + i], c->buf.data() + j * rs + i * es, 4);
        c->w[il] = v;
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage\n"); return 1; }
    const char *mpath = argv[1], *tpath = argv[2]; std::string out = argv[3];
    int n_ctx = atoi(argv[4]), max_chunks = atoi(argv[5]), nth = atoi(argv[6]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 99; ggml_backend_load_all_from_path("/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973");
    llama_model *model = llama_model_load_from_file(mpath, mp);
    if (!model) return 1;
    Cap cap; cap.n_layer = llama_model_n_layer(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ctx; cp.n_threads = nth; cp.n_threads_batch = nth;
    cp.cb_eval = cb; cp.cb_eval_user_data = &cap; cp.n_seq_max = 1;
    llama_context *ctx = llama_init_from_model(model, cp);
    const llama_vocab *vocab = llama_model_get_vocab(model);
    std::ifstream f(tpath); std::stringstream ss; ss << f.rdbuf(); std::string text = ss.str();
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), true, false);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), true, false); }
    toks.resize(n);
    int n_chunks = n / n_ctx; if (max_chunks > 0 && n_chunks > max_chunks) n_chunks = max_chunks;
    fprintf(stderr, "tokens %d, chunks %d\n", n, n_chunks);
    bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<FILE *> fx(cap.n_layer), fi(cap.n_layer), fw(cap.n_layer);
    for (int l = 0; l < cap.n_layer; l++) {
        char p[512];
        snprintf(p, sizeof p, "%s/L%02d.x16", out.c_str(), l); fx[l] = fopen(p, "wb");
        snprintf(p, sizeof p, "%s/L%02d.ids", out.c_str(), l); fi[l] = fopen(p, "wb");
        snprintf(p, sizeof p, "%s/L%02d.w", out.c_str(), l); fw[l] = fopen(p, "wb");
    }
    llama_batch batch = llama_batch_init(n_ctx, 0, 1);
    for (int ch = 0; ch < n_chunks; ch++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = 0;
        for (int i = 0; i < n_ctx; i++) {
            llama_token t = toks[ch * n_ctx + i];
            if (i == 0 && add_bos) t = llama_vocab_bos(vocab);
            batch.token[i] = t; batch.pos[i] = i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = true;  // all rows: avoids the last-layer row crop
            batch.n_tokens++;
        }
        cap.mixed_seen.clear(); cap.x.clear(); cap.ids.clear(); cap.w.clear();
        if (llama_decode(ctx, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int l = 0; l < cap.n_layer; l++) {
            auto &x = cap.x[l]; auto &id = cap.ids[l]; auto &w = cap.w[l];
            if (x.size() != (size_t)n_ctx * 2048 || id.size() != (size_t)n_ctx * 8 || w.size() != (size_t)n_ctx * 8) {
                fprintf(stderr, "layer %d sizes x %zu ids %zu w %zu\n", l, x.size(), id.size(), w.size()); return 1;
            }
            std::vector<ggml_fp16_t> h(x.size()); ggml_fp32_to_fp16_row(x.data(), h.data(), x.size());
            fwrite(h.data(), 2, h.size(), fx[l]); fwrite(id.data(), 4, id.size(), fi[l]); fwrite(w.data(), 4, w.size(), fw[l]);
        }
        if (ch % 10 == 0) fprintf(stderr, "chunk %d/%d\n", ch, n_chunks);
    }
    for (int l = 0; l < cap.n_layer; l++) { fclose(fx[l]); fclose(fi[l]); fclose(fw[l]); }
    fprintf(stderr, "done\n");
    return 0;
}
