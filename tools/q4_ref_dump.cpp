// q4_ref_dump.cpp -- dump the intermediate tensors llama.cpp's own qwen4exp graph names.
//
// The tree has no llama-eval-callback tool, but the machinery it uses is present: llama_context_params.cb_eval plus
// llm_graph_context::cb(), which names every instrumented tensor "<name>-<layer>" (llama-context.cpp:3213). This driver
// supplies that callback, decodes one token, and writes the requested tensors out as f32 so our C11 layer can be compared
// against the reference implementation instead of against a second implementation written from the same reading.
//
// Build (uses the libs already in build/bin):
//   g++ -O2 -std=c++17 -Iinclude -Iggml/include q4_ref_dump.cpp -Lbuild/bin -lllama -lggml -lggml-base -Wl,-rpath,$PWD/build/bin -o q4_ref_dump
//
// Usage: ./q4_ref_dump <model.gguf> <outdir> <token_id> [names...]

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <set>
#include <map>

static std::set<std::string> g_want;
static std::string g_outdir;
static int g_dumped = 0;

static void write_f32(const std::string & name, const float * p, size_t n)
{
    std::string path = g_outdir + "/" + name + ".f32";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); return; }
    fwrite(p, sizeof(float), n, f);
    fclose(f);
    double ss = 0.0; float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) { ss += (double)p[i] * p[i]; if (fabsf(p[i]) > mx) mx = fabsf(p[i]); }
    printf("  %-28s n=%-7zu rms=%-12.6f max=%-12.6f  first=%.6f\n", name.c_str(), n, sqrt(ss / (double)n), mx, (double)p[0]);
    g_dumped++;
}

static bool cb_eval(ggml_tensor * t, bool ask, void * /*user_data*/)
{
    if (ask) return true;                      // compute everything; filtering happens on completion
    if (!t->name[0]) return true;
    const std::string name(t->name);
    // "<name>-<il>": layer 0 only, and only the names asked for
    // names are "<name>-<il>" with il == -1 for globals; two tensors per layer can share a name (hc_mixed appears in
    // both the attention and the ffn half), so keep a per-name counter instead of overwriting.
    std::string base = name;
    const size_t dash = name.rfind('-');
    if (dash != std::string::npos) {
        const std::string il = name.substr(dash + 1);
        if (il == "0" || il == "-1") base = name.substr(0, dash);
        else return true;
    }
    if (!g_want.empty() && !g_want.count(base)) return true;
    static std::map<std::string, int> seen;
    char uniq[128];
    snprintf(uniq, sizeof uniq, "%s%s%d", base.c_str(), (name.substr(dash + 1) == "-1" ? "__global" : ""), seen[base]++);
    const std::string name_out = uniq;

    const size_t n = (size_t)ggml_nelements(t);
    std::vector<float> buf(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
    } else {
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));   // best effort; quantities are f32 here
    }
    write_f32(name_out, buf.data(), n);
    return true;
}

int main(int argc, char ** argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s <model.gguf> <outdir> <token_id> [names...]\n", argv[0]); return 2; }
    g_outdir = argv[2];
    const int tok = atoi(argv[3]);
    for (int i = 4; i < argc; ++i) g_want.insert(argv[i]);

    llama_log_set([](ggml_log_level lvl, const char * msg, void *) {
        if (lvl >= GGML_LOG_LEVEL_WARN) fputs(msg, stderr);
    }, nullptr);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    char ebuf[32] = {0};
    llama_model_meta_val_str(model, "qwen4exp.expert_count", ebuf, sizeof ebuf);
    printf("model: n_layer=%d n_embd=%d experts=%s\n", llama_model_n_layer(model),
           llama_model_n_embd(model), ebuf[0] ? ebuf : "?");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 1; cp.n_ubatch = 1; cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.cb_eval = cb_eval;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx init failed\n"); return 1; }

    llama_token t0 = tok;
    llama_batch batch = llama_batch_get_one(&t0, 1);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    const float * logits = llama_get_logits_ith(ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    int best = 0;
    for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
    printf("argmax next token: %d (logit %.6f)\n", best, (double)logits[best]);
    printf("dumped %d tensors into %s\n", g_dumped, g_outdir.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
