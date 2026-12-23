// include/strata/prefill/tile_groups.hpp - which experts of a prompt pass share an MMQ launch, and how wide its tiles are.
//
// MMQ multiplies an expert's rows in tiles of J (8 to 128, a multiple of 8), every tile a full one: 10 rows in a tile of 128
// cost 128.  Alone, an expert gets the smallest J with the fewest tiles; in a launch with others it gets theirs, and a
// width chosen for the busiest one leaves the others rows of nothing to compute.  So the experts are sorted by their rows
// and cut into launches whose members fit one width.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::prefill::tiles {

constexpr int J_MAX = 128, J_STEP = 8, J_N = J_MAX / J_STEP;

// Costs in rows of one expert multiplied: `tile` reading the weights once more for a tile of any width, `launch` a group's
// own kernels.  Measured with MANTISSA_MMQ_BENCH on an RTX 5070 Laptop: a tile 34 to 66 rows and a launch 110 to 160,
// by the type and shape (Gemma 4's Q4_K the dearest tiles, Mistral's IQ2_XXS the cheapest)
struct Cost {
    double tile = 48, launch = 128;
};

// one launch: the experts [first, first + n) of the list, tiles of j
struct Launch {
    int first = 0, n = 0, j = 0;
};

inline double cost_of(int rows, int j, const Cost& c) { return (double) ((rows + j - 1) / j) * (c.tile + j); }

// The width for a launch over experts of these rows
inline int width(const int* rows, int n, const Cost& c = {}) {
    int best = J_MAX;
    double least = 0;
    for (int j = J_MAX; j >= J_STEP; j -= J_STEP) {
        double v = 0;
        for (int i = 0; i < n; ++i) v += cost_of(rows[i], j, c);
        if (j == J_MAX || v < least) { least = v; best = j; }
    }
    return best;
}

// The experts' rows, in the order the launches take them (sorted: neighbours alike), cut into launches of at most `most`
// experts and `rows_max` rows (one expert may have more), the cheapest cut by `c`
inline std::vector<Launch> plan(const std::vector<int>& rows, int most, int64_t rows_max, const Cost& c = {}) {
    const int n = (int) rows.size();
    std::vector<Launch> out;
    if (n == 0) return out;
    most = std::max(1, most);
    std::vector<double> sum((size_t) (n + 1) * J_N, 0.0);   // [i][j]: the first i experts at width (j + 1) * J_STEP
    std::vector<int64_t> total((size_t) n + 1, 0);
    for (int i = 0; i < n; ++i) {
        total[i + 1] = total[i] + rows[i];
        for (int k = 0; k < J_N; ++k)
            sum[(size_t) (i + 1) * J_N + k] = sum[(size_t) i * J_N + k] + cost_of(rows[i], (k + 1) * J_STEP, c);
    }
    std::vector<double> best((size_t) n + 1, 0.0);
    std::vector<int> from((size_t) n + 1, 0), with((size_t) n + 1, 0);
    for (int i = 1; i <= n; ++i) {
        best[i] = -1;
        for (int b = i - 1; b >= 0 && i - b <= most; --b) {
            if (i - b > 1 && total[i] - total[b] > rows_max) break;
            double least = -1;
            int k_best = J_N - 1;
            for (int k = J_N - 1; k >= 0; --k) {
                const double v = sum[(size_t) i * J_N + k] - sum[(size_t) b * J_N + k];
                if (least < 0 || v < least) { least = v; k_best = k; }
            }
            const double v = best[b] + c.launch + least;
            if (best[i] < 0 || v < best[i]) { best[i] = v; from[i] = b; with[i] = (k_best + 1) * J_STEP; }
        }
    }
    for (int i = n; i > 0; i = from[i]) out.push_back({from[i], i - from[i], with[i]});
    std::reverse(out.begin(), out.end());
    return out;
}

}  // namespace strata::prefill::tiles
