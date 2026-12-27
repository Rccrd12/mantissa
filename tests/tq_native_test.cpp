// tests/tq_native_test.cpp - Gyro's trellis types as native experts on the CPU (native_expert.hpp): an expert's gate, up
// and down rows, stored rotated, against the same product in floating point; one token against several; the split bases
// against the blob; two types in one layer.  `--time`: one thread's speed.
#include "strata/artifact/hadamard.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "../src/kernels/cpu/tq_native.hpp"
#include "../src/kernels/cpu/tq_rows.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = strata::kernels::cpu;

static int fails = 0;
static void check(bool ok, const char* what, double v) {
    std::printf("  %-58s %.2e  %s\n", what, v, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        n += (double) b[i] * b[i];
    }
    return std::sqrt(d / n);
}

// rows of random blocks with scales near 0.01, and their values as stored
static void make_rows(int type, int n, int rows, std::mt19937& rng, uint8_t* w, size_t row_bytes, std::vector<float>& v) {
    v.resize((size_t) rows * n);
    const size_t bb = cpu::tq::block_bytes(type);
    int8_t q[128];
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < n / 128; ++b) {
            uint8_t* p = w + (size_t) r * row_bytes + (size_t) b * bb;
            for (size_t i = 2; i < bb; ++i) p[i] = (uint8_t) rng();
            const int e = 8, m = (int) (rng() & 0x3FF);             // 2^(8 - 15) (1 + m / 1024)
            const uint16_t h = (uint16_t) (e << 10 | m);
            std::memcpy(p, &h, 2);
            cpu::tq::decode_block(type, p, q);
            const float d = std::ldexp(1.0f + (float) m / 1024.0f, e - 15) * cpu::tq::kScale;
            for (int i = 0; i < 128; ++i) v[(size_t) r * n + 128 * b + i] = d * q[i];
        }
}

static void run(int tg, int tu, int td, bool timed) {
    const int H = 2048, FF = 512, NT = 5;
    std::printf("gate %d up %d down %d\n", tg, tu, td);
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt_mixed(tg, tu, td, H, FF, f, err)) { check(false, err.c_str(), 0); return; }
    std::mt19937 rng((unsigned) (tg * 7 + tu * 3 + td));
    std::vector<uint8_t> blob(f.bytes);
    std::vector<float> G, U, D, sx(H), sh(FF);
    make_rows(tg, H, FF, rng, blob.data(), f.gu_row, G);
    make_rows(tu, H, FF, rng, blob.data() + f.up_off, f.u_row, U);
    make_rows(td, FF, H, rng, blob.data() + f.down_off, f.d_row, D);
    for (auto& s : sx) s = rng() & 1 ? 1.0f : -1.0f;
    for (auto& s : sh) s = rng() & 1 ? 1.0f : -1.0f;
    f.gu_signs = sx.data();
    f.d_signs = sh.data();
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) NT * H), hr((size_t) NT * FF), yr((size_t) NT * H);
    for (auto& v : x) v = nd(rng);
    std::vector<uint8_t> xq((size_t) NT * f.act_bytes), hq((size_t) NT * f.h_bytes);
    std::vector<const void*> xp(NT), hp(NT);
    for (int t = 0; t < NT; ++t) {
        std::vector<float> rx(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H);
        strata::hadamard128(rx.data(), sx.data(), H);
        std::vector<float> h(FF);
        for (int r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int i = 0; i < H; ++i) {
                g += (double) G[(size_t) r * H + i] * rx[(size_t) i];
                u += (double) U[(size_t) r * H + i] * rx[(size_t) i];
            }
            h[(size_t) r] = hr[(size_t) t * FF + r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
        strata::hadamard128(h.data(), sh.data(), FF);
        for (int r = 0; r < H; ++r) {
            double y = 0;
            for (int i = 0; i < FF; ++i) y += (double) D[(size_t) r * FF + i] * h[(size_t) i];
            yr[(size_t) t * H + r] = (float) y;
        }
        cpu::native_quant_act(f, x.data() + (size_t) t * H, xq.data() + (size_t) t * f.act_bytes);
        xp[(size_t) t] = xq.data() + (size_t) t * f.act_bytes;
    }
    std::vector<float> ff((size_t) NT * FF), ff1(ff), ffs(ff), y((size_t) NT * H), y1(y), ys(y);
    std::vector<float*> fp(NT), yp(NT), fsp(NT), ysp(NT);
    for (int t = 0; t < NT; ++t) {
        fp[(size_t) t] = ff.data() + (size_t) t * FF;
        fsp[(size_t) t] = ffs.data() + (size_t) t * FF;
        yp[(size_t) t] = y.data() + (size_t) t * H;
        ysp[(size_t) t] = ys.data() + (size_t) t * H;
    }
    cpu::native_gu_rows(f, blob.data(), xp.data(), NT, fp.data(), 0, 300);   // (two ranges, as two threads take them)
    cpu::native_gu_rows(f, blob.data(), xp.data(), NT, fp.data(), 300, FF);
    for (int t = 0; t < NT; ++t) {
        float* o = ff1.data() + (size_t) t * FF;
        cpu::native_gu_rows(f, blob.data(), &xp[(size_t) t], 1, &o, 0, FF);
        cpu::native_quant_h(f, hr.data() + (size_t) t * FF, hq.data() + (size_t) t * f.h_bytes);
        hp[(size_t) t] = hq.data() + (size_t) t * f.h_bytes;
    }
    cpu::native_down_rows(f, blob.data(), hp.data(), NT, yp.data(), 0, 1000);
    cpu::native_down_rows(f, blob.data(), hp.data(), NT, yp.data(), 1000, H);
    for (int t = 0; t < NT; ++t) {
        float* o = y1.data() + (size_t) t * H;
        cpu::native_down_rows(f, blob.data(), &hp[(size_t) t], 1, &o, 0, H);
    }
    check(rel(ff, hr) < 2e-2, "gate/up against floating point", rel(ff, hr));
    check(rel(y, yr) < 1e-2, "down against floating point", rel(y, yr));
    check(std::memcmp(ff.data(), ff1.data(), ff.size() * 4) == 0, "gate/up: a window as its tokens one at a time", rel(ff, ff1));
    check(std::memcmp(y.data(), y1.data(), y.size() * 4) == 0, "down: a window as its tokens one at a time", rel(y, y1));
    if (const auto fn = tg == 144 ? cpu::tq_rows_e_core() : nullptr; fn != nullptr) {
        for (int nt = 1; nt <= NT; ++nt) {
            std::vector<float> a((size_t) NT * FF), b(a);
            std::vector<float*> ap, bp;
            for (int t = 0; t < nt; ++t) { ap.push_back(a.data() + (size_t) t * FF); bp.push_back(b.data() + (size_t) t * FF); }
            fn(tg, blob.data(), f.gu_row, H, xp.data(), nt, ap.data(), 0, FF);
            cpu::tq_rows()(tg, blob.data(), f.gu_row, H, xp.data(), nt, bp.data(), 0, FF);
            check(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "gate: an E-core's code as the others'", rel(a, b));
        }
    }
    std::vector<float> r0(x.begin(), x.begin() + H), r1(r0);
    cpu::tq_rotate(r0.data(), sx.data(), H);
    strata::hadamard128(r1.data(), sx.data(), H);
    check(std::memcmp(r0.data(), r1.data(), r0.size() * 4) == 0, "the rotation as hadamard128", rel(r0, r1));
    if (!f.mixed()) {
        cpu::native_gu_rows_split(f, blob.data(), blob.data() + f.up_off, xp.data(), NT, fsp.data(), 0, FF);
        cpu::native_down_rows_split(f, blob.data() + f.down_off, hp.data(), NT, ysp.data(), 0, H);
        check(std::memcmp(ff.data(), ffs.data(), ff.size() * 4) == 0, "gate/up: split bases as the blob", rel(ff, ffs));
        check(std::memcmp(y.data(), ys.data(), y.size() * 4) == 0, "down: split bases as the blob", rel(y, ys));
    }
    f.gu_signs = nullptr;                                                    // the rotation matters: without it, noise
    cpu::native_quant_act(f, x.data(), xq.data());
    float* o = ff1.data();
    cpu::native_gu_rows(f, blob.data(), xp.data(), 1, &o, 0, FF);
    ff1.resize(FF);
    hr.resize(FF);
    check(rel(ff1, hr) > 0.5, "gate/up without the rotation differ", rel(ff1, hr));
    if (!timed) return;
    for (int nt : {1, 4}) {
        const int it = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i) {
            cpu::native_gu_rows(f, blob.data(), xp.data(), nt, fp.data(), 0, FF);
            cpu::native_down_rows(f, blob.data(), hp.data(), nt, yp.data(), 0, H);
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
        std::printf("  one thread, %d token%s: %.0f us an expert (%.2f GB/s)\n", nt, nt > 1 ? "s" : "", us, (double) f.bytes / us / 1e3);
    }
}

int main(int argc, char** argv) {
    const bool timed = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    for (int t : {144, 145, 146, 147, 148, 149, 150, 151}) run(t, t, t, timed);
    run(145, 145, 146, timed);   // Gyro-S
    run(148, 148, 149, timed);   // Gyro-L
    run(145, 146, 144, false);
    std::printf("tq_native_test: %d failures\n", fails);
    return fails ? 1 : 0;
}
