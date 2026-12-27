// ram_watch.hpp - how much RAM will be free in a moment, for the experts mantissa-nemochonk keeps there (expert_store.inc).
//
// A program that loads takes 2 GB a second, and what the engine gives back takes about as long to go: when little is left
// free it is too late (10 GB asked for at once left Windows 0.01 GB on the laptop, 27 December).  So a fall that goes on
// counts for the second to come.
#pragma once

#include <algorithm>
#include <deque>

namespace nemo {

class RamWatch {
public:
    static constexpr double kSpan = 0.4;    // seconds a fall is taken over: less may be one allocation
    static constexpr double kStale = 3.0;   // and a look older than this says nothing
    static constexpr double kAhead = 1.0;   // what comes in this many seconds counts,
    static constexpr double kMost = 2.5;    // up to so many GB: a fall may end at once

    // the GB free at t (seconds), and those to act on: less where they have been falling
    double soon(double t, double gb) {
        while (!looks_.empty() && t - looks_.front().t > kStale) looks_.pop_front();
        while (looks_.size() > 1 && t - looks_[1].t >= kSpan) looks_.pop_front();   // (the first: the last one old enough)
        const double dt = looks_.empty() ? 0.0 : t - looks_.front().t;
        const double fall = dt >= kSpan ? std::max(0.0, (looks_.front().gb - gb) / dt) : 0.0;
        looks_.push_back({t, gb});
        return gb - std::min(kMost, fall * kAhead);
    }
    // the engine itself took or gave RAM: what was free before says nothing
    void reset() { looks_.clear(); }

private:
    struct Look { double t, gb; };
    std::deque<Look> looks_;
};

}  // namespace nemo
