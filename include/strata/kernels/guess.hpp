// include/strata/kernels/guess.hpp - how well a layer's experts can be told before the layer has run (MANTISSA_GUESS=1).
//
// A layer's missing experts are known only once its router has run, and the window then waits for them.  The router run
// on an earlier state of the residual streams gives a guess, and what the guess has right can be on its way meanwhile.
// This only counts how much that is: nothing is fetched and the tokens are the same.
#pragma once

#include <cstdint>

namespace strata::kernels {

constexpr int kGuessWidths = 6;   ///< the guess is each token's best 4, 6, 8, 10, 12 or 16 experts
constexpr int kGuessWidth[kGuessWidths] = {4, 6, 8, 10, 12, 16};
/// [0] experts the tokens used | [1] distinct ones not in the VRAM | then for each width: used and guessed | not in the
/// VRAM, used and guessed | not in the VRAM, guessed and not used
constexpr int kGuessCounts = 2 + 3 * kGuessWidths;

/// Adds one layer of a window to out[kGuessCounts].  guess: n_tok rows of 256 router scores; ids: the experts the tokens
/// took, k each; res_layer: the layer's 256 VRAM slots (below 0: not there).
void guess_count(const float* guess, const int32_t* ids, const int32_t* res_layer, int n_tok, int k,
                 unsigned long long* out, void* stream);

}  // namespace strata::kernels
