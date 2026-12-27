// iq_tables.cpp - the tables trunk_iq.cuh's kernels decode IQ1_S to IQ3_S with, from ggml's grids (third_party/ggml, MIT).
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "trunk_kernels.hpp"

namespace nemo {

std::vector<uint32_t> iq_tables() {   // (in the order of trunk_iq.cuh's IQ_S3 .. IQ_XXS)
    std::vector<uint32_t> t;
    // eight weights as nibbles, the first one lowest
    const auto nibbles = [&](auto&& of) {
        uint32_t w = 0;
        for (int j = 0; j < 8; ++j) w |= (uint32_t) of(j) << (4 * j);
        t.push_back(w);
    };
    // four weights of a grid with their signs
    const auto four = [&](uint32_t g, int signs) {
        uint32_t w = 0;
        for (int j = 0; j < 4; ++j) {
            const int m = (g >> (8 * j)) & 255;
            w |= (uint32_t) (uint8_t) ((signs >> j) & 1 ? -m : m) << (8 * j);
        }
        t.push_back(w);
    };
    const auto magnitude = [](uint64_t g, int j) { return (int) (g >> (8 * j + 4)) & 3; };   // 8, 25, 43 -> 0, 1, 2
    for (int k = 0; k < 8192; ++k) four(iq3s_grid[(k & 255) | (k >> 12) << 8], k >> 8);
    for (int k = 0; k < 4096; ++k) four(iq3xxs_grid[k & 255], k >> 8);
    for (int k = 0; k < 4096; ++k) nibbles([&](int j) { return (int) ((int8_t) (iq1s_grid[k & 2047] >> (8 * j)) + 1) | (k >> 11) << 2; });
    for (int k = 0; k < 1024; ++k) nibbles([&](int j) { return magnitude(iq2s_grid[k], j); });
    for (int k = 0; k < 256; ++k) nibbles([&](int j) { return ((k >> j) & 1) << 2; });
    for (int k = 0; k < 512; ++k) nibbles([&](int j) { return magnitude(iq2xs_grid[k], j); });
    for (int k = 0; k < 128; ++k) {
        int minus = 0;
        for (int j = 0; j < 7; ++j) minus ^= k >> j & 1;
        nibbles([&](int j) { return ((k | minus << 7) >> j & 1) << 2; });
    }
    for (int k = 0; k < 256; ++k) nibbles([&](int j) { return magnitude(iq2xxs_grid[k], j); });
    return t;
}

}  // namespace nemo
