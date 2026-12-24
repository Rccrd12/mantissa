// src/spec/mtp_window_test.cpp - the MTP's window: what it asks for, checks and learns.
#include "strata/spec/mtp_window.hpp"

#include <cstdio>
#include <random>
#include <vector>

using strata::spec::MtpWindow;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    fails += !ok;
}

// A text whose guesses hold as often as `hold` says of the chance they state, on a PC where a round takes base + row x its
// rows: the tokens a second of the last 600 of 1000 rounds, and the mean rows.
template <class Hold>
static double write(MtpWindow& w, int spec, double stated, double base, double row, Hold hold, double* rows = nullptr) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 3.0);
    double tokens = 0, ms = 0, sum = 0;
    for (int i = 0; i < 1000; ++i) {
        std::vector<float> q((size_t) spec, 0.0f);
        int n = 0;
        do q[(size_t) n++] = (float) std::clamp(stated + 0.25 * (u(rng) - 0.5), 0.05, 0.999);
        while (n < spec - 1 && w.more(q.data(), n));
        const int T = w.rows(q.data(), spec - 1);
        int a = 0;
        while (a < T - 1 && u(rng) < hold(q[(size_t) a])) ++a;
        const double t = base + row * T + 0.8 * n + noise(rng) + (i % 50 == 0 ? 200.0 : 0.0);
        w.guesses(q.data(), T - 1, a);
        w.round(T, a + 1, t);
        if (i >= 400) tokens += a + 1, ms += base + row * T + 0.8 * n, sum += T;
    }
    if (rows) *rows = sum / 600;
    return 1000 * tokens / ms;
}

int main() {
    const auto as_measured = [](double q) { return q < 0.9 ? 0.55 * q : q < 0.97 ? 0.64 : 0.94; };
    const auto never = [](double) { return 0.02; };
    const auto always = [](double) { return 0.99; };
    {
        MtpWindow w;
        const float sure[] = {0.99f, 0.99f, 0.99f, 0.99f}, unsure[] = {0.6f, 0.6f, 0.0f, 0.0f}, low[] = {0.1f, 0.0f, 0.0f, 0.0f};
        check(w.rows(sure, 4) == 5, "sure guesses are all checked");
        check(w.rows(unsure, 4) == 2, "a second unlikely guess is not checked");
        check(w.rows(low, 4) == 2, "the first guess always is");
        check(w.rows(sure, 0) == 1, "no room for a guess: one row");
        check(w.more(sure, 3) && !w.more(low, 1), "another guess only after likely ones");
        check(w.chance(0.75) > 0.35 && w.chance(0.75) < 0.47, "the stated chance is put right");
    }
    {
        double easy = 0, hard = 0;
        MtpWindow w;
        write(w, 5, 0.97, 14, 2.7, as_measured, &easy);
        write(w, 5, 0.6, 14, 2.7, as_measured, &hard);
        check(easy > 3.0 && hard < 2.2, "long windows on easy text, short ones on hard text, with one memory");
    }
    {
        MtpWindow w;
        write(w, 5, 0.8, 14, 2.7, never);
        const double after_bad = w.chance(0.9);
        write(w, 5, 0.8, 14, 2.7, always);
        check(after_bad < 0.3 && w.chance(0.9) > 0.8, "the chances follow what held on the text");
    }
    {
        double cheap = 0, dear = 0;
        MtpWindow a, b;
        write(a, 5, 0.85, 14, 0.8, as_measured, &cheap);
        write(b, 5, 0.85, 14, 6.0, as_measured, &dear);
        check(cheap > dear + 0.4, "more rows where a row is cheap");
        check(std::abs(b.row_ms() - 6.0) < 2.0 && a.row_ms() < 2.0, "a row's ms is measured, through noise and stalls");
    }
    std::printf(fails ? "%d checks failed\n" : "all checks passed\n", fails);
    return fails != 0;
}
