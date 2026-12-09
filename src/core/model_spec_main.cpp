// src/core/model_spec_main.cpp - mantissa-spec: a GGUF's ModelSpec (include/strata/core/model_spec.hpp), printed.
//
//   mantissa-spec MODEL.gguf          (the first part of a split model opens the others beside it)
#include "strata/core/model_spec.hpp"

#include <cstdio>
#include <memory>
#include <regex>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: mantissa-spec MODEL.gguf\n"); return 2; }
    try {
        const std::string path = argv[1];
        strata::GgufFile first(path);
        std::vector<std::unique_ptr<strata::GgufFile>> parts;
        std::vector<const strata::GgufFile*> others;
        const strata::MetaValue* n = first.get("split.count");
        std::smatch m;
        static const std::regex shard(R"(^(.*-)(\d{5})(-of-)(\d{5})(\.gguf)$)");
        if (n && n->is_num() && n->num() > 1 && std::regex_match(path, m, shard))
            for (int i = 2; i <= (int) n->num(); ++i) {
                char num[16];
                std::snprintf(num, sizeof num, "%05d", i);
                parts.push_back(std::make_unique<strata::GgufFile>(m[1].str() + num + m[3].str() + m[4].str() + m[5].str()));
                others.push_back(parts.back().get());
            }
        strata::core::ModelSpec spec;
        std::string err;
        if (!strata::core::read_model_spec(first, spec, err, others)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::fputs(strata::core::describe(spec).c_str(), stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
