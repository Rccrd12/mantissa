// head_products_test.cpp - MLA's products by head on Q8_0 codes (head_products.cuh) on the CPU (tests/cuda_on_cpu.hpp):
// every sum against the file's values, for the widths and the tokens a pass has, the rope beside them bit for bit, and
// the FP16 the prompt's products read.  No GPU needed.
#include "cuda_on_cpu.hpp"

struct double2 { double x, y; };
#define STRATA_PDL_ENTRY()
#define STRATA_PDL_WEIGHTS_FIRST()
namespace strata::kernels::pdl {
template <class T> static T early(const T* p) { return *p; }
}
#include "head_products.cuh"

using namespace strata::blocks::heads;

static int fails = 0;
static std::mt19937 rng(11);
template <class T> struct Wide {   // (cudaMalloc's alignment)
    using value_type = T;
    Wide() = default;
    template <class U> Wide(const Wide<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(256))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(256)); }
    template <class U> bool operator==(const Wide<U>&) const { return true; }
};
template <class T> using Vec = std::vector<T, Wide<T>>;

template <int NT, int PW> static void product(int H, int rows, int cols, int T, int rope) {
    std::normal_distribution<float> nd;
    const size_t n = (size_t) H * rows * cols;
    std::vector<uint8_t> file(n / 32 * 34);
    std::vector<float> value(n);
    for (size_t b = 0; b < n / 32; ++b) {
        const __half d = __float2half(1e-3f * (1.0f + (float) (rng() % 100) / 100.0f));
        std::memcpy(&file[34 * b], &d, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t c = (int8_t) (rng() & 255);
            file[34 * b + 2 + i] = (uint8_t) c;
            value[32 * b + i] = __half2float(d) * c;
        }
    }
    Vec<uint8_t> w(packed_bytes(n));
    pack(file.data(), n, w.data());

    const size_t head = (size_t) cols + rope, tok = H * head;   // (a head's row: the product's input, then its rope part)
    Vec<float> x(T * tok), y((size_t) T * H * rows + 1, -7.0f);
    for (float& v : x) v = nd(rng);
    Vec<float> want = x;
    std::vector<double2> tab((size_t) T * std::max(1, rope / 2));
    for (size_t i = 0; i < tab.size(); ++i) tab[i] = {std::cos(0.37 * (double) i), std::sin(0.37 * (double) i)};
    const int neox = T % 2;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < rope / 2; ++i) {
                float* p = &want[t * tok + h * head + cols];
                const int a = neox ? i : 2 * i, b = neox ? i + rope / 2 : 2 * i + 1;
                const double2 cs = tab[(size_t) t * (rope / 2) + i];
                const float x0 = p[a], x1 = p[b];
                p[a] = (float) (x0 * cs.x - x1 * cs.y);
                p[b] = (float) (x0 * cs.y + x1 * cs.x);
            }
    const int nb = (rows + kRows - 1) / kRows;
    launch(H * nb + (rope ? H : 0), (T + NT - 1) / NT, 256, [&] {
        k_by_head<NT, PW>(x.data(), tok, head, w.data(), rows, cols, y.data(), (size_t) H * rows, (size_t) rows, H, T,
                          rope ? x.data() + cols : nullptr, rope, tab.data(), neox);
    });
    double worst = 0.0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int r = 0; r < rows; ++r) {
                double s = 0.0, size = 0.0;
                for (int i = 0; i < cols; ++i) {
                    const double v = (double) value[((size_t) h * rows + r) * cols + i] * x[t * tok + h * head + i];
                    s += v;
                    size += std::fabs(v);
                }
                worst = std::max(worst, std::fabs(y[((size_t) t * H + h) * rows + r] - s) / size);
            }
    const bool same = std::memcmp(x.data(), want.data(), x.size() * 4) == 0 && y.back() == -7.0f;
    std::vector<__half> half(n);
    launch(3, 1, 256, [&] { k_unpack(w.data(), n, half.data()); });
    size_t off = 0;
    for (size_t i = 0; i < n; ++i) off += half[i].b != __float2half(value[i]).b;
    const bool ok = worst < 1e-6 && same && off == 0;
    std::printf("%s  %d heads of %d x %d, %d tokens in %ds, rope %d: off by %.1e at most, %zu FP16 values differ\n", ok ? "ok  " : "FAIL", H,
                rows, cols, T, NT, rope, worst, off);
    fails += !ok;
}

int main() {
    product<1, 16>(2, 64, 192, 1, 64);    // GLM-4.7-Flash's W_kb ...
    product<4, 16>(1, 64, 192, 4, 64);
    product<1, 32>(2, 64, 512, 1, 0);     // ... and its W_vb
    product<3, 32>(1, 32, 512, 3, 0);
    product<4, 8>(1, 40, 128, 7, 32);     // DeepSeek's W_kb, rows that end inside a block, tokens past one block's
    product<2, 32>(1, 32, 288, 2, 0);
    std::printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails != 0;
}
