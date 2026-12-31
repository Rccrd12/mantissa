// src/moe/cpu_rows.inc - the CPU lane's integer row kernels (cpu_lane.cpp includes them once a set of instructions).
// RK(name) names a set's copy, RK_ATTR is its compiler attribute, RK_DOT(u, s) the dots of unsigned codes and signed int8
// four at a time, RK_SCALE(a, p, s) a + the pair sums p (int16) times s, RK_WIDE whether RK_DOT takes codes up to 255.
//
// A kernel gives one row's product with NX activations (1 to 4): the row's codes are unpacked once for all of them, and each
// gets the operations it would get alone, so its bits don't depend on NX.
// The activations' sums are variables of their own (a0 .. a3), not an array: MSVC keeps an array in memory, and every sum
// would wait for the store of the one before.
#define RK_EACH(S) S(0) if constexpr (NX > 1) { S(1) } if constexpr (NX > 2) { S(2) } if constexpr (NX > 3) { S(3) }

// The types of 32-weight blocks (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL) and IQ4_XS, eight of them a super-block: the sum over
// the blocks of d_b d8_b dot(codes, q_b), and the codes' offset
template <int TYPE, int NX>
RK_ATTR static void RK(row32)(const uint8_t* row, const Q8* const* xs, float* o) {
    // (BB: a block's bytes, its codes the last 16 or 32 of them)
    constexpr int BB = TYPE == 2 || TYPE == 20 ? 18 : TYPE == 3 ? 20 : TYPE == 6 ? 22 : TYPE == 7 ? 24 : TYPE == 23 ? 16 : 34;
    constexpr bool kBook = TYPE == 20 || TYPE == 23, kSigned = TYPE == 8 || kBook;   // (nibbles of a codebook; signed weights)
    constexpr bool kFlip = kSigned && !RK_WIDE;   // (signed weights as |w| and q's sign; else as w + 128)
    constexpr bool kSum = TYPE == 3 || TYPE == 7;   // (an offset a block)
    constexpr float kOff = TYPE == 2 ? -8.0f : TYPE == 6 ? -16.0f : kSigned ? -128.0f : 1.0f;
    const int nb = xs[0]->n / 32;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, z0 = a0, z1 = a0, z2 = a0, z3 = a0;
    const Q8 &x0 = *xs[0], &x1 = *xs[NX > 1 ? 1 : 0], &x2 = *xs[NX > 2 ? 2 : 0], &x3 = *xs[NX > 3 ? 3 : 0];
    const int8_t *q0 = x0.q.data(), *q1 = x1.q.data(), *q2 = x2.q.data(), *q3 = x3.q.data();
    const __m256i m4 = _mm256_set1_epi8(0x0F), shift = _mm256_setr_epi64x(0, 0, 4, 4);
    const __m256i spread = _mm256_setr_epi64x(0, 0x0101010101010101LL, 0x0202020202020202LL, 0x0303030303030303LL),
                  bit = _mm256_set1_epi64x((long long) 0x8040201008040201ULL), b5 = _mm256_set1_epi8(0x10);
    const __m256i top = _mm256_set1_epi8((char) 0x80);
    __m256i book = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) strata::kvalues_iq4nl));
    if (kBook && !kFlip) book = _mm256_xor_si256(book, top);
    alignas(32) float f0[8], f1[8], f2[8], f3[8];
    const uint8_t* p = row;
    for (int g = 0; g < nb; g += 8) {   // (eight blocks' scales and offsets at a time)
        const int n = nb - g < 8 ? nb - g : 8;
        const __m256i in = _mm256_cmpgt_epi32(_mm256_set1_epi32(n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        __m256 d, m = _mm256_setzero_ps();
        if (TYPE == 23) {
            d = iq4xs_scales(p);
            p += 8;
        } else {
            d = halves<BB>(p, n);
            if (kSum) m = halves<BB>(p + 2, n);
        }
#define RK_ONE(T) { \
        const __m256 dd = _mm256_mul_ps(d, _mm256_maskload_ps(x##T.d.data() + g, in)); \
        _mm256_store_ps(f##T, dd); \
        if (kSum) z##T = _mm256_fmadd_ps(m, _mm256_maskload_ps(x##T.sum.data() + g, in), z##T); \
        else if (!kFlip) z##T = _mm256_fmadd_ps(dd, _mm256_cvtepi32_ps(_mm256_maskload_epi32(x##T.qsum.data() + g, in)), z##T); }
        RK_EACH(RK_ONE)
#undef RK_ONE
        for (int i = 0; i < n; ++i, p += BB) {
            __m256i c, w = _mm256_setzero_si256();
            if (TYPE == 8) {
                w = _mm256_loadu_si256((const __m256i*) (p + 2));
                c = kFlip ? _mm256_sign_epi8(w, w) : _mm256_xor_si256(w, top);
            } else {
                c = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (p + BB - 16)));
                c = _mm256_and_si256(_mm256_srlv_epi64(c, shift), m4);   // (the low nibbles, then the high ones)
                if (kBook) {
                    c = w = _mm256_shuffle_epi8(book, c);
                    if (kFlip) c = _mm256_sign_epi8(w, w);
                }
                if (TYPE == 6 || TYPE == 7) {   // (32 bits before them, the codes' fifth: bit j to byte j)
                    int32_t hi;
                    std::memcpy(&hi, p + BB - 20, 4);
                    const __m256i s = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(hi), spread), bit);
                    c = _mm256_or_si256(c, _mm256_and_si256(_mm256_cmpeq_epi8(s, bit), b5));
                }
            }
            const size_t at = (size_t) (g + i) * 32;
#define RK_ONE(T) { \
            __m256i q = _mm256_loadu_si256((const __m256i*) (q##T + at)); \
            if (kFlip) q = _mm256_sign_epi8(q, w); \
            a##T = _mm256_fmadd_ps(_mm256_broadcast_ss(f##T + i), _mm256_cvtepi32_ps(RK_DOT(c, q)), a##T); }
            RK_EACH(RK_ONE)
#undef RK_ONE
        }
    }
#define RK_ONE(T) o[T] = hsum(_mm256_fmadd_ps(z##T, _mm256_set1_ps(kOff), a##T));
    RK_EACH(RK_ONE)
#undef RK_ONE
}

// The same for the 256-weight super-blocks of Q4_K and Q5_K: 8 sub-blocks, each d sc_j code - dmin mn_j (6-bit sc and mn),
// so a super-block's dots times their scales add up as integers.
template <int TYPE, int NX>
RK_ATTR static void RK(row_k)(const uint8_t* row, const Q8* const* xs, float* o) {
    constexpr int BB = TYPE == 12 ? 144 : 176;
    const int nsb = xs[0]->n / 256;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const Q8 &x0 = *xs[0], &x1 = *xs[NX > 1 ? 1 : 0], &x2 = *xs[NX > 2 ? 2 : 0], &x3 = *xs[NX > 3 ? 3 : 0];
    const int8_t *q0 = x0.qk.data(), *q1 = x1.qk.data(), *q2 = x2.qk.data(), *q3 = x3.qk.data();
    const __m256i m4 = _mm256_set1_epi8(0x0F), b5 = _mm256_set1_epi8(0x10);
    const uint8_t* p = row;
    for (int sb = 0; sb < nsb; ++sb, p += BB) {
        uint32_t u[3];
        std::memcpy(u, p + 4, 12);
        constexpr uint32_t km1 = 0x3f3f3f3f, km2 = 0x0f0f0f0f, km3 = 0x03030303;
        const uint32_t s0 = u[0] & km1, s1 = (u[2] & km2) | (((u[0] >> 6) & km3) << 4);
        const uint32_t n0 = u[1] & km1, n1 = ((u[2] >> 4) & km2) | (((u[1] >> 6) & km3) << 4);
        const __m256i sc = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) s1 << 32 | s0)));   // (sc_j in 32 bits)
        const __m256i mn = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) n1 << 32 | n0)));
        const __m256i sw = _mm256_or_si256(sc, _mm256_slli_epi32(sc, 16));   // (twice, for the pair sums)
        const float d = h2f(p), dmin = -h2f(p + 2);
        __m256i i0 = _mm256_setzero_si256(), i1 = i0, i2 = i0, i3 = i0;
        const __m256i qh = TYPE == 13 ? _mm256_loadu_si256((const __m256i*) (p + 16)) : m4;
        const uint8_t* qs = p + BB - 128;
#define RK_PART(C) { \
        const __m256i v = _mm256_loadu_si256((const __m256i*) (qs + 32 * C)); \
        __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4); \
        if (TYPE == 13) {   /* (bit 2C of qh[l] is weight l's fifth, bit 2C + 1 weight 32 + l's) */ \
            const __m256i h = C < 2 ? _mm256_slli_epi16(qh, C < 2 ? 4 - 2 * C : 0) : _mm256_srli_epi16(qh, C < 2 ? 0 : 2 * C - 4); \
            lo = _mm256_or_si256(lo, _mm256_and_si256(h, b5)); \
            hi = _mm256_or_si256(hi, _mm256_and_si256(_mm256_srli_epi16(h, 1), b5)); \
        } \
        const __m256i sl = _mm256_permutevar8x32_epi32(sw, _mm256_set1_epi32(2 * C)), sh = _mm256_permutevar8x32_epi32(sw, _mm256_set1_epi32(2 * C + 1)); \
        RK_EACH(RK_ONE) }
#define RK_ONE(T) { const __m256i* q = (const __m256i*) (q##T + (size_t) sb * 256 + 64 * kC); \
        i##T = RK_SCALE(i##T, _mm256_maddubs_epi16(lo, _mm256_loadu_si256(q)), sl); \
        i##T = RK_SCALE(i##T, _mm256_maddubs_epi16(hi, _mm256_loadu_si256(q + 1)), sh); }
        { constexpr int kC = 0; RK_PART(0) }
        { constexpr int kC = 1; RK_PART(1) }
        { constexpr int kC = 2; RK_PART(2) }
        { constexpr int kC = 3; RK_PART(3) }
#undef RK_ONE
#undef RK_PART
        // (the mins times the 32s' sums of q, both within 16 bits)
#define RK_ONE(T) { const float dk = x##T.dk[sb]; \
        const __m256i ms = _mm256_madd_epi16(mn, _mm256_loadu_si256((const __m256i*) (x##T.bsum.data() + (size_t) sb * 8))); \
        a##T = _mm256_fmadd_ps(_mm256_set1_ps(d * dk), _mm256_cvtepi32_ps(i##T), a##T); \
        a##T = _mm256_fmadd_ps(_mm256_set1_ps(dmin * dk), _mm256_cvtepi32_ps(ms), a##T); }
        RK_EACH(RK_ONE)
#undef RK_ONE
    }
#define RK_ONE(T) o[T] = hsum(a##T);
    RK_EACH(RK_ONE)
#undef RK_ONE
}

// Q6_K: a scale a 16 weights (int8), codes 0 .. 63 less 32; the 32s are taken off as 32 sum_j sc_j (the 16's sum of q)
template <int NX>
RK_ATTR static void RK(row_q6k)(const uint8_t* row, const Q8* const* xs, float* o) {
    const int nsb = xs[0]->n / 256;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const Q8 &x0 = *xs[0], &x1 = *xs[NX > 1 ? 1 : 0], &x2 = *xs[NX > 2 ? 2 : 0], &x3 = *xs[NX > 3 ? 3 : 0];
    const int8_t *q0 = x0.qk.data(), *q1 = x1.qk.data(), *q2 = x2.qk.data(), *q3 = x3.qk.data();
    const __m256i m4 = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    const uint8_t* p = row;
    for (int sb = 0; sb < nsb; ++sb, p += 210) {
        const __m256i sc = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (p + 192)));
        const float d = h2f(p + 208);
        __m256i i0, i1, i2, i3;
#define RK_ONE(T) i##T = _mm256_slli_epi32(_mm256_sub_epi32(_mm256_setzero_si256(), \
        _mm256_madd_epi16(sc, _mm256_loadu_si256((const __m256i*) (x##T.b16.data() + (size_t) sb * 16)))), 5);
        RK_EACH(RK_ONE)
#undef RK_ONE
#define RK_PART(H, K, CODES) { \
        const __m256i c = CODES; \
        const __m256i s = _mm256_shuffle_epi8(H ? sh : sl, _mm256_add_epi8(_mm256_set1_epi16((short) (0x0100 + 0x0404 * K)), odd)); \
        const size_t at = (size_t) sb * 256 + 128 * H + 32 * K; \
        RK_EACH(RK_ONE) }
#define RK_ONE(T) i##T = RK_SCALE(i##T, _mm256_maddubs_epi16(c, _mm256_loadu_si256((const __m256i*) (q##T + at))), s);
#define RK_HALF(H) { \
        const __m256i qh = _mm256_loadu_si256((const __m256i*) (p + 128 + 32 * H)); \
        const __m256i l0 = _mm256_loadu_si256((const __m256i*) (p + 64 * H)), l1 = _mm256_loadu_si256((const __m256i*) (p + 64 * H + 32)); \
        RK_PART(H, 0, _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30))) \
        RK_PART(H, 1, _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30))) \
        RK_PART(H, 2, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_and_si256(qh, m30))) \
        RK_PART(H, 3, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30))) }
        // (eight scales in each lane; of a part, its first 16 weights take scale 2K, the others 2K + 1)
        const __m256i sl = _mm256_permute4x64_epi64(sc, 0x44), sh = _mm256_permute4x64_epi64(sc, 0xee);
        const __m256i odd = _mm256_setr_epi64x(0, 0, 0x0202020202020202LL, 0x0202020202020202LL);
        RK_HALF(0)
        RK_HALF(1)
#undef RK_ONE
#undef RK_PART
#undef RK_HALF
#define RK_ONE(T) a##T = _mm256_fmadd_ps(_mm256_set1_ps(d * x##T.dk[sb]), _mm256_cvtepi32_ps(i##T), a##T);
        RK_EACH(RK_ONE)
#undef RK_ONE
    }
#define RK_ONE(T) o[T] = hsum(a##T);
    RK_EACH(RK_ONE)
#undef RK_ONE
}

// Gyro's trellis types (tq_rows.hpp): blocks of 128 weights, a scale each, their steps read from the codebook by a gather, or
// by plain loads (LOADS) sixteen blocks ahead of their products.  The same bits either way
template <int TYPE, int NX, bool LOADS>
RK_ATTR static void RK(row_tq)(const uint8_t* row, const Q8* const* xs, float* o) {
    namespace tq = strata::kernels::cpu::tq;
    constexpr int BB = (int) strata::kernels::tq_block_bytes(TYPE), AHEAD = 16;
    const int nb = xs[0]->n / tq::kBlock;
    const int* tab = (const int*) tq::state_table();
    const tq::Shuffle<TYPE> sh;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const Q8 &x0 = *xs[0], &x1 = *xs[NX > 1 ? 1 : 0], &x2 = *xs[NX > 2 ? 2 : 0], &x3 = *xs[NX > 3 ? 3 : 0];
    const int8_t *q0 = x0.q.data(), *q1 = x1.q.data(), *q2 = x2.q.data(), *q3 = x3.q.data();
    const float *d0 = x0.d.data(), *d1 = x1.d.data(), *d2 = x2.d.data(), *d3 = x3.d.data();
    alignas(32) uint32_t w4[LOADS ? AHEAD * 32 : 8];
    const uint8_t* p = row;
    for (int b = 0; b < nb; ++b, p += BB) {
        if (LOADS && b % AHEAD == 0) tq::blocks_by_loads<TYPE>(row, b, nb - b < AHEAD ? nb - b : AHEAD, w4);
        const __m256i* ready = (const __m256i*) (w4 + (LOADS ? b % AHEAD * 32 : 0));
        const __m256 d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(word(p))));
#define RK_PART(C) { \
        const __m256i w = LOADS ? _mm256_load_si256(ready + C) : sh.template weights<C>(tab, p + 2), c = _mm256_sign_epi8(w, w); \
        const size_t at = (size_t) b * 4 + C; \
        RK_EACH(RK_ONE) }
#define RK_ONE(T) { \
        const __m256i q = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q##T + at * 32)), w); \
        a##T = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_broadcast_ss(d##T + at)), _mm256_cvtepi32_ps(RK_DOT(c, q)), a##T); }
        RK_PART(0)
        RK_PART(1)
        RK_PART(2)
        RK_PART(3)
#undef RK_ONE
#undef RK_PART
    }
#define RK_ONE(T) o[T] = hsum(a##T) * tq::kScale;
    RK_EACH(RK_ONE)
#undef RK_ONE
}
#undef RK_EACH

template <int NX>
static RowFn RK(row_of)(int type) {
    if (strata::kernels::tq_type(type)) {
        const bool loads = book_by_loads();
#define RK_TQ(TYPE) case TYPE: return loads ? RK(row_tq)<TYPE, NX, true> : RK(row_tq)<TYPE, NX, false>;
        switch (type) {
        RK_TQ(144) RK_TQ(145) RK_TQ(146) RK_TQ(147) RK_TQ(148) RK_TQ(149) RK_TQ(150) RK_TQ(151)
        }
#undef RK_TQ
    }
    switch (type) {
    case 2: return RK(row32)<2, NX>;
    case 3: return RK(row32)<3, NX>;
    case 6: return RK(row32)<6, NX>;
    case 7: return RK(row32)<7, NX>;
    case 8: return RK(row32)<8, NX>;
    case 12: return RK(row_k)<12, NX>;
    case 13: return RK(row_k)<13, NX>;
    case 14: return RK(row_q6k)<NX>;
    case 20: return RK(row32)<20, NX>;
    case 23: return RK(row32)<23, NX>;
    default: return nullptr;
    }
}
