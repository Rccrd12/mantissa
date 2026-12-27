// src/nemochonk/ram_watch.hpp: a fall counts before the RAM is gone, and nothing else does.
#include "ram_watch.hpp"

#include <cmath>
#include <cstdio>

static int bad = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++bad; std::printf("FAIL %s\n", what); }
}

int main() {
    using nemo::RamWatch;
    const double least = 1.5;
    {   // steady, up and down a little: what is free
        RamWatch w;
        double low = 9;
        for (int i = 0; i < 100; ++i) low = std::min(low, w.soon(i * 0.1, 4.0 + 0.05 * (i % 2)));
        check(low > 3.8, "steady");
    }
    {   // 2 GB a second from 5 GB: noticed while more than 3 are left, before `least` is all there is
        RamWatch w;
        for (int i = 0; i < 20; ++i) w.soon(i * 0.1, 5.0);
        double at = 0;
        for (int i = 0; i < 40 && at == 0; ++i) {
            const double gb = 5.0 - 0.2 * i;
            if (w.soon(2.0 + i * 0.1, gb) < least) at = gb;
        }
        check(at > 3.0 && at < 4.0, "a fast fall");
    }
    {   // a slow one, 50 MB a second: no earlier than its own second
        RamWatch w;
        double at = 0;
        for (int i = 0; i < 2000 && at == 0; ++i) {
            const double gb = 5.0 - 0.005 * i;
            if (w.soon(i * 0.1, gb) < least) at = gb;
        }
        check(std::fabs(at - 1.55) < 0.02, "a slow fall");
    }
    {   // one allocation of 1 GB: counted for a while, then no more
        RamWatch w;
        for (int i = 0; i < 20; ++i) w.soon(i * 0.1, 6.0);
        double low = 9, last = 0;
        for (int i = 0; i < 20; ++i) low = std::min(low, last = w.soon(2.0 + i * 0.1, 5.0));
        check(low >= 5.0 - RamWatch::kMost, "never more than kMost");
        check(last == 5.0, "over once it stops");
    }
    {   // looks far apart (no request for a while) or none before: nothing to go by
        RamWatch w;
        check(w.soon(0, 2.0) == 2.0, "the first look");
        check(w.soon(10, 1.8) == 1.8, "a stale one");
        w.soon(11, 1.0);
        w.reset();
        check(w.soon(11.5, 0.9) == 0.9, "after a reset");
    }
    {   // a look a second, as with no request: the fall between two of them
        RamWatch w;
        w.soon(0, 6.0);
        check(std::fabs(w.soon(1, 4.0) - 2.0) < 1e-9, "once a second");
    }
    {   // RAM given back at 1.4 GB free: not at 3 again, at 3.6 yes, though 5.2 were left at the start
        check(!RamWatch::again(3.0, least, 5.2, 1.0), "too little for a piece");
        check(RamWatch::again(3.6, least, 5.2, 1.0), "a piece again");
        check(RamWatch::again(3.3, least, 1.75, 1.0) && RamWatch::again(2.8, least, 1.75, 1.0), "where less was left at the start");
    }
    std::printf(bad ? "%d failed\n" : "ram watch ok\n", bad);
    return bad != 0;
}
