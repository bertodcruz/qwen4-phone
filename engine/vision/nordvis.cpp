// nordvis: encode one image with the Qwen4 vision tower (llama.cpp mtmd, CPU) and write its embedding rows for nord.
//   nordvis VOCAB.gguf MMPROJ.gguf IMAGE OUT.emb [max_tokens=576] [threads=4] [cpus=0-3]
// OUT.emb: int32 magic 'NVE1', nx (cols), ny (rows), n_embd, then nx*ny*n_embd float32 rows in token order (row-major).
// Exits right after, so its memory (vision tower ~0.5-0.9 GB) is gone before the engine prefills.
// stdout: "OK nx ny n_embd encode_s total_s" or "ERR msg".
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <unistd.h>
#ifdef __ANDROID__
#include <sched.h>
#endif

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void quiet(ggml_log_level lvl, const char * text, void *) { if (lvl >= GGML_LOG_LEVEL_ERROR || getenv("NORDVIS_LOG")) fputs(text, stderr); }

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: nordvis VOCAB.gguf MMPROJ.gguf IMAGE OUT.emb [max_tokens] [threads] [cpus a-b]\n"); return 2; }
    const double t0 = now();
    int max_tok = argc > 5 ? atoi(argv[5]) : 576, nth = argc > 6 ? atoi(argv[6]) : 4;
#ifdef __ANDROID__
    if (argc > 7) {   // pin to the given cores (default: leave the engine's big cores alone)
        cpu_set_t cs; CPU_ZERO(&cs);   // "0-3" or "7,6,0,1"
        for (char * s = argv[7]; *s; ) { int a = strtol(s, &s, 10), b = a; if (*s == '-') b = strtol(s + 1, &s, 10); for (int c = a; c <= b; c++) CPU_SET(c, &cs); if (*s == ',') s++; else if (*s) break; }
        sched_setaffinity(0, sizeof cs, &cs);
    }
#endif
    llama_log_set(quiet, nullptr); mtmd_helper_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { printf("ERR cannot load vocab %s\n", argv[1]); return 1; }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false; cp.n_threads = nth; cp.print_timings = false; cp.warmup = false;
    cp.image_max_tokens = max_tok;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) { printf("ERR cannot load mmproj %s\n", argv[2]); return 1; }
    mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, argv[3], false, mtmd_helper_init_opt_default());
    if (!bw.bitmap) { printf("ERR cannot decode image %s\n", argv[3]); return 1; }
    mtmd_input_text txt; std::string prompt = std::string("x") + mtmd_default_marker() + "x"; txt.text = prompt.c_str(); txt.text_len = prompt.size(); txt.add_special = false; txt.parse_special = true;
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bms[1] = { bw.bitmap };
    if (mtmd_tokenize(ctx, chunks, &txt, bms, 1)) { printf("ERR tokenize failed\n"); return 1; }
    const mtmd_input_chunk * img = nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++)
        if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) img = mtmd_input_chunks_get(chunks, i);
    if (!img) { printf("ERR no image chunk\n"); return 1; }
    const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(img);
    const size_t n = mtmd_image_tokens_get_n_tokens(it);
    uint32_t nx = 0, ny = 0;
    for (size_t i = 0; i < n; i++) { mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(it, 0, i); if (p.x + 1 > nx) nx = p.x + 1; if (p.y + 1 > ny) ny = p.y + 1; }
    if ((size_t)nx * ny != n) { printf("ERR grid %ux%u != %zu tokens\n", nx, ny, n); return 1; }
    const double te = now();
    if (mtmd_encode_chunk(ctx, img)) { printf("ERR encode failed\n"); return 1; }
    const double enc = now() - te;
    const float * e = mtmd_get_output_embd(ctx);
    const int ne = 2048;   // Qwen4 projector output (= text n_embd); a vocab-only model reports 0
    std::string tmp = std::string(argv[4]) + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb"); if (!f) { printf("ERR cannot write %s\n", argv[4]); return 1; }
    int32_t hdr[4] = { 0x3145564e, (int32_t)nx, (int32_t)ny, ne };
    fwrite(hdr, 4, 4, f);
    if (!e || fwrite(e, sizeof(float) * ne, n, f) != n) { fclose(f); printf("ERR short write (n %zu ne %d e %p)\n", n, ne, (const void *)e); return 1; }
    fclose(f); rename(tmp.c_str(), argv[4]);
    printf("OK %u %u %d %.2f %.2f\n", nx, ny, ne, enc, now() - t0); fflush(stdout);
    _exit(0);   // skip teardown, the OS frees everything
}
