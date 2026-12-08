// tools/gemma4/llama_tokenize.cpp - llama.cpp's own tokenization of a corpus, the oracle tools/gemma4/tok_check.py
// holds tools/strata_tokenizer.py's "gemma4" scheme to.  No weights are read (vocab_only).
//   llama_tokenize MODEL.gguf CORPUS OUT
//   CORPUS: the texts, each ended by a 0x1E byte.  OUT: one line of ids per text (special tokens parsed, no BOS added).
#include "llama.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: llama_tokenize MODEL CORPUS OUT\n"); return 2; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::ifstream in(argv[2], std::ios::binary);
    std::stringstream ss; ss << in.rdbuf();
    const std::string all = ss.str();
    FILE* out = std::fopen(argv[3], "w");
    size_t pos = 0;
    int n_texts = 0;
    while (pos < all.size()) {
        size_t end = all.find('\x1e', pos);
        if (end == std::string::npos) end = all.size();
        const std::string text = all.substr(pos, end - pos);
        pos = end + 1;
        int n = -llama_tokenize(vocab, text.c_str(), (int) text.size(), nullptr, 0, false, true);
        std::vector<llama_token> t(n > 0 ? n : 0);
        if (n > 0 && llama_tokenize(vocab, text.c_str(), (int) text.size(), t.data(), n, false, true) < 0) return 1;
        for (size_t i = 0; i < t.size(); ++i) std::fprintf(out, i ? " %d" : "%d", t[i]);
        std::fprintf(out, "\n");
        ++n_texts;
    }
    std::fclose(out);
    std::printf("%d texts\n", n_texts);
    llama_model_free(model);
    return 0;
}
