// tools/gemma4/llama_logits.cpp - llama.cpp's own logits for a prompt, the reference a new model's port is held to.
//
//     llama_logits -m MODEL.gguf (-f PROMPT.txt | -T IDS.txt) -n 32 -o OUT [-ngl 0] [-t 16]
//
// PROMPT.txt is the exact text (chat format included; special tokens are parsed); IDS.txt, token ids instead
// (space separated: a test model with no real tokenizer).  The prompt is read in one batch
// with logits on every position, then N tokens are generated greedy, one at a time.  Writes:
//
//   OUT.tokens   the prompt's token ids, a line, then the generated ones, a line (space separated)
//   OUT.logits   float32, (n_prompt + N) rows of n_vocab: row i is the logits after token i
//   OUT.txt      the generated text, and the timings
//
// Built against llama.cpp (link libllama); tools/gemma4/README.md says how.  -ngl 0 (the default) runs on the CPU: the
// reference is then llama.cpp's CPU path, which does not depend on the GPU kernels being compared against it.
#include "llama.h"

#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");
    std::string model_path, prompt_path, ids_path, out = "llama";
    int n_gen = 32, ngl = 0, threads = 0;
    for (int i = 1; i < argc; ++i) {
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        if (!std::strcmp(argv[i], "-m")) model_path = next("-m");
        else if (!std::strcmp(argv[i], "-f")) prompt_path = next("-f");
        else if (!std::strcmp(argv[i], "-T")) ids_path = next("-T");
        else if (!std::strcmp(argv[i], "-n")) n_gen = std::atoi(next("-n"));
        else if (!std::strcmp(argv[i], "-o")) out = next("-o");
        else if (!std::strcmp(argv[i], "-ngl")) ngl = std::atoi(next("-ngl"));
        else if (!std::strcmp(argv[i], "-t")) threads = std::atoi(next("-t"));
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (model_path.empty() || (prompt_path.empty() == ids_path.empty())) {
        std::fprintf(stderr, "usage: llama_logits -m MODEL.gguf (-f PROMPT.txt | -T IDS.txt) [-n 32] [-o OUT] [-ngl 0] [-t N]\n");
        return 2;
    }
    std::ifstream pf(prompt_path.empty() ? ids_path : prompt_path, std::ios::binary);
    std::stringstream ss;
    ss << pf.rdbuf();
    const std::string prompt = ss.str();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "cannot load %s\n", model_path.c_str()); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks;
    if (!ids_path.empty()) {
        std::stringstream is(prompt);
        for (int t; is >> t;) toks.push_back(t);
    } else {
        const int n = -llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), nullptr, 0, true, true);
        toks.resize((size_t) n);
        if (llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), n, true, true) < 0) {
            std::fprintf(stderr, "tokenize failed\n");
            return 1;
        }
    }
    const int n_prompt = (int) toks.size();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (n_prompt + n_gen + 8);
    cp.n_batch = (uint32_t) n_prompt;
    cp.n_ubatch = (uint32_t) n_prompt;
    if (threads > 0) { cp.n_threads = threads; cp.n_threads_batch = threads; }
    cp.no_perf = false;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "cannot create the context\n"); return 1; }

    FILE* lf = std::fopen((out + ".logits").c_str(), "wb");
    if (!lf) { std::fprintf(stderr, "cannot write %s.logits\n", out.c_str()); return 1; }
    auto argmax = [&](const float* l) {
        int b = 0;
        for (int v = 1; v < n_vocab; ++v) if (l[v] > l[b]) b = v;
        return b;
    };

    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n_prompt; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[(size_t) i]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { std::fprintf(stderr, "prompt failed\n"); return 1; }
    const auto t1 = std::chrono::steady_clock::now();
    llama_token next = 0;
    for (int i = 0; i < n_prompt; ++i) {
        const float* l = llama_get_logits_ith(ctx, i);
        std::fwrite(l, sizeof(float), (size_t) n_vocab, lf);
        if (i == n_prompt - 1) next = argmax(l);
    }
    std::vector<llama_token> gen;
    for (int s = 0; s < n_gen; ++s) {
        gen.push_back(next);
        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, next);
        const llama_pos pos = n_prompt + s;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { std::fprintf(stderr, "decode failed\n"); return 1; }
        const float* l = llama_get_logits_ith(ctx, -1);
        std::fwrite(l, sizeof(float), (size_t) n_vocab, lf);
        next = argmax(l);
    }
    const auto t2 = std::chrono::steady_clock::now();
    std::fclose(lf);

    FILE* tf = std::fopen((out + ".tokens").c_str(), "w");
    for (int i = 0; i < n_prompt; ++i) std::fprintf(tf, "%s%d", i ? " " : "", toks[(size_t) i]);
    std::fprintf(tf, "\n");
    for (size_t i = 0; i < gen.size(); ++i) std::fprintf(tf, "%s%d", i ? " " : "", gen[i]);
    std::fprintf(tf, "\n");
    std::fclose(tf);

    std::string text;
    for (llama_token t : gen) {
        char buf[256];
        const int n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true);
        if (n > 0) text.append(buf, (size_t) n);
    }
    const double pm = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double gm = std::chrono::duration<double, std::milli>(t2 - t1).count();
    FILE* xf = std::fopen((out + ".txt").c_str(), "w");
    std::fprintf(xf, "%s\n\nprompt %d tokens in %.0f ms (%.1f tok/s); %d generated in %.0f ms (%.2f tok/s); n_vocab %d\n",
                 text.c_str(), n_prompt, pm, n_prompt / pm * 1000.0, n_gen, gm, n_gen / gm * 1000.0, n_vocab);
    std::fclose(xf);
    std::printf("%s\n\nprompt %d tokens %.1f tok/s, %d generated %.2f tok/s\n", text.c_str(), n_prompt,
                n_prompt / pm * 1000.0, n_gen, n_gen / gm * 1000.0);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
