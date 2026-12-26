// include/strata/moe/prompt_split.hpp - which of the experts a prompt's layer misses the GPU copies in and which the CPU
// computes, when both work at the same time (nemochonk_main.cu's moe_grouped).  Host code only:
// tests/moe/prompt_split_test.cpp runs it.
//
// A copy costs the same whatever the number of tokens that picked the expert, the CPU computes a row for each of them: the
// GPU takes the experts with the most rows.  An expert of three rows was worth its copy and one of two wasn't, always: in a
// chat message of 40 tokens nearly every expert has one or two, and the GPU waited for the CPU most of the layer.
#pragma once

#include <algorithm>
#include <vector>

namespace strata::moe {

struct Missing {
    int e = 0, rows = 0;
    bool here = true;   // in the pinned RAM the GPU copies from
};

class PromptSplit {
public:
    // sorts the experts, and returns how many of the first ones are the GPU's: those of `always` rows or more, then as many
    // as end with the CPU's.  One that isn't here goes to the GPU before one of as many rows that is
    int gpu(std::vector<Missing>& v, int always) {
        std::stable_sort(v.begin(), v.end(), [](const Missing& a, const Missing& b) {
            return a.rows != b.rows ? a.rows > b.rows : a.here < b.here;
        });
        int n = 0;
        double rest = 0;
        for (const Missing& m : v) {
            if (m.rows >= always) ++n;
            else rest += m.rows;
        }
        const int least = n;
        while (n < (int) v.size() && (n + 1) * copy_ < rest) rest -= v[(size_t) n++].rows;
        moved_ = n > least;
        left_ = n < (int) v.size();
        return n;
    }
    // once the layer is done: whether the CPU ended after the GPU
    void ended(bool cpu_last) {
        if (cpu_last && left_) copy_ = std::max(copy_ / STEP, 0.1);
        else if (!cpu_last && moved_) copy_ = std::min(copy_ * STEP, 10.0);
    }
    double copy() const { return copy_; }

private:
    static constexpr double STEP = 1.12;
    double copy_ = 0.8;   // what a copy takes, in rows of the CPU's
    bool moved_ = false, left_ = false;
};

}  // namespace strata::moe
