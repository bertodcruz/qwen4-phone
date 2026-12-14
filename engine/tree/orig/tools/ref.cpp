// Reference logits from llama.cpp: decode prompt one token at a time, then greedy generate.
// usage: ref MODEL NGL "prompt" NGEN OUT.bin [cpu_threads]
// OUT.bin: int32 n_total, int32 n_prompt, int32 n_vocab, int32 tokens[n_total], float logits[n_total][n_vocab]
// logits[i] = distribution after feeding tokens[0..i]
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage\n"); return 1; }
    const char *path = argv[1]; int ngl = atoi(argv[2]); std::string prompt = argv[3];
    int ngen = atoi(argv[4]); const char *out = argv[5]; int nth = argc > 6 ? atoi(argv[6]) : 16;
    ggml_backend_load_all_from_path("/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973");
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = ngl;
    llama_model *model = llama_model_load_from_file(path, mp);
    if (!model) return 2;
    auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = 512; cp.n_threads = nth; cp.n_threads_batch = nth;
    llama_context *ctx = llama_init_from_model(model, cp);
    const llama_vocab *vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> toks(prompt.size() + 16);
    int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), toks.data(), toks.size(), false, true);
    toks.resize(n);
    int np = n;
    std::vector<float> logits;
    for (int i = 0; i < np + ngen; i++) {
        llama_token t = toks[i];
        llama_batch b = llama_batch_get_one(&t, 1);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 3; }
        float *l = llama_get_logits_ith(ctx, -1);
        logits.insert(logits.end(), l, l + nv);
        if (i >= np - 1 && (int)toks.size() < np + ngen) {
            int best = 0; for (int j = 1; j < nv; j++) if (l[j] > l[best]) best = j;
            toks.push_back(best);
        }
        if ((int)toks.size() <= i + 1) break;
    }
    int nt = toks.size(); int nl = logits.size() / nv;
    FILE *f = fopen(out, "wb");
    fwrite(&nl, 4, 1, f); fwrite(&np, 4, 1, f); fwrite(&nv, 4, 1, f); fwrite(toks.data(), 4, nl, f);
    fwrite(logits.data(), 4, logits.size(), f); fclose(f);
    printf("tokens:"); for (int i = 0; i < nt; i++) printf(" %d", toks[i]); printf("\n");
    std::string s; for (int i = np; i < nt; i++) { char buf[256]; int k = llama_token_to_piece(vocab, toks[i], buf, sizeof buf, 0, true); if (k > 0) s.append(buf, k); }
    printf("gen: %s\n", s.c_str());
    return 0;
}
