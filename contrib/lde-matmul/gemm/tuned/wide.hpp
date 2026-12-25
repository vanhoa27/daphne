// GEMM for 4- and 8-byte types when C has some 10 to 100 rows. Included by
// avx512.hpp inside its namespace and target region.
//
// With M rows, an element of B is used only M times. If B lies in L3 or memory,
// packing it first takes a third to half as long as computing with it, and nothing
// is computed meanwhile. So this reads B in place, right from where it is, while
// computing C^T = B^T A^T: elements of B are broadcast and multiplied with vectors
// of the small A^T.
//
// It takes 32 rows of B at a time and moves along them, or 48 if B is in L3. Then the
// hardware prefetcher of L2, which follows up to 32 streams, does most of the
// fetching. It matters that it does: lines prefetched by the core itself occupy its 12
// fill buffers for as long as memory takes to deliver them.
//
// The price is that all sums are loaded and stored every 32 inner indices:
// 22 products per cycle for float instead of 28.
//
// Integers use Winograd's inner product, see winograd.hpp, where rows 2q and 2q + 1 of
// B make a pair. Its terms are summed up over all inner indices and subtracted from
// the sums at the end.

// One inner index: acc += B[p, :]^T * A[:, p]^T.
template <typename T, size_t MR, size_t NV>
[[gnu::always_inline]] inline void wideStep(const T *b, const T *packedA, typename Simd<T>::V (&acc)[MR][NV]) {
    using S = Simd<T>;
    typename S::V column[NV];
#pragma GCC unroll 8
    for (size_t v = 0; v < NV; ++v)
        column[v] = S::load(packedA + v * S::W);
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i) {
        const auto x = S::broadcast(b + i);
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::fma(x, column[v], acc[i][v]);
    }
}

#ifndef WCOPYAHEAD
#define WCOPYAHEAD 64
#endif
// Columns of B that the tile copies next to each other meanwhile.
constexpr size_t NEAR_STEP = 192;
template <typename T> struct NextStrip {
    const T *b;
    size_t ldb;
    T *near;
    typename Simd<T>::Mask last;
    template <size_t VECTORS> [[gnu::always_inline]] void copyRow() {
        using S = Simd<T>;
#pragma GCC unroll 4
        for (size_t v = 0; v + 1 < VECTORS; ++v)
            S::store(near + v * S::W, S::load(b + v * S::W));
        S::store(near + (VECTORS - 1) * S::W, S::load(b + (VECTORS - 1) * S::W, last));
        b += ldb;
        near += NEAR_STEP / sizeof(T);
    }
};

// T[MR x NV vectors] += B[kc x MR]^T * A^T[kc x NV vectors], or = if accumulate is
// not set. Rows of B are ldb apart. FETCH: prefetch along all of them.
template <typename T, size_t MR, size_t NV, bool FETCH, size_t COPY = 0>
    requires std::is_floating_point_v<T>
[[gnu::always_inline]] inline void wideTile(size_t kc, const T *b, size_t ldb, const T *packedA, T *t, size_t ldt,
                                            bool accumulate, NextStrip<T> next = {}) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    typename S::V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = accumulate ? S::load(t + i * ldt + v * W) : S::zero();
    const auto fetch = [&](const T *row) __attribute__((always_inline, target(TARGET_ISA))) {
        // As many lines as the tile is wide, from one line behind it on.
        constexpr size_t WIDTH = roundUp(MR * sizeof(T), CACHE_LINE);
        if constexpr (FETCH && COPY > 0) {
#pragma GCC unroll 4
            for (size_t l = 0; l < WIDTH; l += CACHE_LINE)
                _mm_prefetch(reinterpret_cast<const char *>(next.b) + WCOPYAHEAD + CACHE_LINE + l, _MM_HINT_T1);
            next.template copyRow<COPY>();
        } else if constexpr (FETCH)
#pragma GCC unroll 4
            for (size_t l = 0; l < WIDTH; l += CACHE_LINE)
                _mm_prefetch(reinterpret_cast<const char *>(row) + WIDTH + CACHE_LINE + l, _MM_HINT_T1);
    };
    for (; kc >= 2; kc -= 2, b += 2 * ldb, packedA += 2 * NV * W) {
        fetch(b);
        fetch(b + ldb);
        wideStep<T, MR, NV>(b, packedA, acc);
        wideStep<T, MR, NV>(b + ldb, packedA + NV * W, acc);
    }
    if (kc) {
        fetch(b);
        wideStep<T, MR, NV>(b, packedA, acc);
    }
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            S::store(t + i * ldt + v * W, acc[i][v]);
}

// The same for integers, without the terms. T has to start as zeros.
template <typename T, size_t MR, size_t NV, bool FETCH>
    requires std::is_integral_v<T>
[[gnu::always_inline]] inline void wideTile(size_t kc, const T *b, size_t ldb, const T *packedA, T *t, size_t ldt, bool) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    if (kc >= 4)
        winogradLoop<MR, NV, true, FETCH>(kc / 4, b, ldb, packedA, t, nullptr, ldt);
    // The last block of inner indices may not consist of whole rounds.
    for (size_t p = kc / 4 * 4; p < kc; p += 2)
        for (size_t i = 0; i < MR; ++i)
            for (size_t v = 0; v < NV; ++v) {
                const auto even = S::load(packedA + (p * NV + v) * W), x = S::broadcast(b + p * ldb + i);
                const auto product = p + 1 == kc ? S::mul(x, even)
                                                 : S::mul(S::add(x, S::load(packedA + ((p + 1) * NV + v) * W)),
                                                          S::add(S::broadcast(b + (p + 1) * ldb + i), even));
                T *sum = t + i * ldt + v * W;
                S::store(sum, S::add(S::load(sum), product));
            }
}

// terms[j] += sum over q of B[2q, j] * B[2q + 1, j], for one vector of columns.
template <typename T>
[[gnu::always_inline]] inline void addTermsOfB(size_t kc, const T *b, size_t ldb, typename Simd<T>::Mask mask, T *terms) {
    using S = Simd<T>;
    auto sum = S::load(terms, mask);
    for (size_t q = 0; q < kc / 2; ++q, b += 2 * ldb)
        sum = S::add(sum, S::mul(S::load(b, mask), S::load(b + ldb, mask)));
    S::store(terms, sum, mask);
}

#ifndef WCOPYAHEAD
#define WCOPYAHEAD 64
#endif
template <typename T> constexpr size_t WIDE_MR = std::is_floating_point_v<T> ? FP_MR : INT_MR;
template <typename T> constexpr size_t WIDE_NV = std::is_floating_point_v<T> ? FP_NV : INT_NV;

// T[nc x m] += B[kc x nc]^T * A^T[kc x m] for all tiles, LAST vectors being in the
// last tile of a row. m is a multiple of the vector size. For integers, also adds
// to the terms of the columns of B.
template <typename T, size_t LAST>
void wideKernel(size_t kc, size_t nc, size_t m, const T *b, size_t ldb, const T *packedA, T *t, bool accumulate,
                T *termsOfB) {
    constexpr size_t W = Simd<T>::W, NV = WIDE_NV<T>, NR = NV * W;
    static const size_t NEAR = explore("GEMM_NEAR", 0);
    const bool collide = std::is_floating_point_v<T> && (NEAR == 2 || (NEAR && kc <= 48 && ldb * sizeof(T) % 1024 == 0));
    alignas(64) T near[2][48 * NEAR_STEP / sizeof(T)];
    bool other = false;
    const T *from = b;
    size_t fromStep = ldb;
    size_t j = 0;
    // For few vectors, tiles with 24 sums, for the reasons given in fp_tall_avx512.hpp. The
    // compiler manages these: the elements of B are next to each other.
    if constexpr (std::is_floating_point_v<T> && LAST <= 3)
        if (m == LAST * W)
            for (constexpr size_t TALL = 24 / LAST; j + TALL <= nc; j += TALL) {
                constexpr size_t VECTORS = divUp(TALL, W);
                if (collide && j + 2 * TALL <= nc) {
                    wideTile<T, TALL, LAST, true, VECTORS>(kc, from, fromStep, packedA, t + j * m, m, accumulate,
                        {b + j + TALL, ldb, near[other], Simd<T>::firstLanes(TALL - (VECTORS - 1) * W)});
                    from = near[other], fromStep = NEAR_STEP / sizeof(T), other = !other;
                } else {
                    wideTile<T, TALL, LAST, true>(kc, from, fromStep, packedA, t + j * m, m, accumulate);
                    from = b + j + TALL, fromStep = ldb;
                }
            }

    const size_t tiles = divUp(nc - j, WIDE_MR<T>);
    const EvenCut heights(nc - j, tiles);
    size_t haveTerms = 0;
    for (size_t r = 0; r < tiles; ++r) {
        const size_t mr = heights[r];
        // Just before their columns are used, because this loads them into L1.
        if constexpr (std::is_integral_v<T>)
            for (; haveTerms < j + mr; haveTerms += W)
                addTermsOfB(kc, b + haveTerms, ldb, Simd<T>::firstLanes(std::min(W, nc - haveTerms)),
                            termsOfB + haveTerms);
        withConstant<WIDE_MR<T>>(mr, [&]<size_t MR>(Constant<MR>) __attribute__((always_inline, target(TARGET_ISA))) {
            const T *x = b + j;
            T *out = t + j * m;
            if constexpr (std::is_floating_point_v<T>)
                if (collide) {
                    const T *y = from; const size_t step = fromStep;
                    const size_t after = std::min<size_t>(6, nc - j - MR);
                    const NextStrip<T> next = {b + j + (after ? MR : 0), ldb, near[other], Simd<T>::firstLanes(after ? after : MR)};
                    from = near[other], fromStep = NEAR_STEP / sizeof(T), other = !other;
                    if (m <= NR)
                        return wideTile<T, MR, LAST, true, 1>(kc, y, step, packedA, out, m, accumulate, next);
                    wideTile<T, MR, NV, true, 1>(kc, y, step, packedA, out, m, accumulate, next);
                    size_t i = NR;
                    for (; i + NR < m; i += NR)
                        wideTile<T, MR, NV, false>(kc, y, step, packedA + i * kc, out + i, m, accumulate);
                    return wideTile<T, MR, LAST, false>(kc, y, step, packedA + i * kc, out + i, m, accumulate);
                }
            if (m <= NR)
                return wideTile<T, MR, LAST, true>(kc, x, ldb, packedA, out, m, accumulate);
            wideTile<T, MR, NV, true>(kc, x, ldb, packedA, out, m, accumulate);
            size_t i = NR;
            for (; i + NR < m; i += NR)
                wideTile<T, MR, NV, false>(kc, x, ldb, packedA + i * kc, out + i, m, accumulate);
            wideTile<T, MR, LAST, false>(kc, x, ldb, packedA + i * kc, out + i, m, accumulate);
        });
        j += mr;
    }
}

template <typename T> struct WideKernels {
    using Fn = void (*)(size_t, size_t, size_t, const T *, size_t, const T *, T *, bool, T *);
    template <size_t... V> static constexpr std::array<Fn, WIDE_NV<T>> all(std::index_sequence<V...>) {
        return {wideKernel<T, V + 1>...};
    }
    static constexpr auto table = all(std::make_index_sequence<WIDE_NV<T>>{});
};

struct WideScratch {
    Scratch a, t, terms;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread. B must
// not be transposed.
template <typename T> void wideDriver(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = Simd<T>;
    constexpr bool INTEGER = std::is_integral_v<T>;
    constexpr size_t W = S::W, NV = WIDE_NV<T>, NR = NV * W;
    static thread_local WideScratch scratch;
    static const size_t DEPTH = explore("GEMM_WKC", 0), SUMS = explore("GEMM_WT", 512 << 10) / sizeof(T);

    const size_t M = i1 - i0, N = j1 - j0, m = roundUp(M, W);
    const size_t KC = DEPTH ? DEPTH : pr.K * pr.N * sizeof(T) < WIDE_L3_BYTES ? 48 : 32;
    // The sums have to stay in L2. Blocks of integers consist of whole rounds.
    const size_t ncMax = divUp(N, divUp(N * m, SUMS)), kcMax = roundUp(evenPart(pr.K, KC), INTEGER ? 4 : 1);
    // All of A^T at once, so that it is packed only once.
    T *packedA = scratch.a.get<T>(m * pr.K), *t = scratch.t.get<T>(ncMax * m);
    T *termsOfA = scratch.terms.get<T>(m + roundUp(ncMax, W) + NR), *termsOfB = termsOfA + m;
    if (INTEGER)
        std::fill_n(termsOfA, m, T(0));
    const Problem<T> swapped = pr.transposed(nullptr, 0);
    for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
        const size_t kc = std::min(kcMax, pr.K - p0);
        T *block = packedA + p0 * m;
        packBlock(swapped, p0, kc, i0, M, NV, block);
        if constexpr (INTEGER)
            for (size_t i = 0; i < m; i += NR) {
                const size_t vectors = std::min(NV, (m - i) / W);
                T *terms = termsOfB; // free until the columns come
                panelTerms(block + i * kc, kc, vectors, terms);
                for (size_t v = 0; v < vectors; ++v)
                    S::store(termsOfA + i + v * W, S::add(S::load(termsOfA + i + v * W), S::load(terms + v * W)));
            }
    }

    const auto kernel = WideKernels<T>::table[(m / W - 1) % NV];
    for (size_t jc = j0; jc < j1; jc += ncMax) {
        const size_t nc = std::min(ncMax, j1 - jc);
        if (INTEGER) {
            std::fill_n(t, nc * m, T(0));
            std::fill_n(termsOfB, nc, T(0));
        }
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax)
            kernel(std::min(kcMax, pr.K - p0), nc, m, pr.b(p0, jc), pr.ldb, packedA + p0 * m, t, p0 != 0, termsOfB);
        if constexpr (INTEGER)
            for (size_t j = 0; j < nc; ++j) {
                const auto term = S::broadcast(termsOfB + j);
                for (size_t i = 0; i < m; i += W)
                    S::store(t + j * m + i, S::sub(S::sub(S::load(t + j * m + i), term), S::load(termsOfA + i)));
            }
        transposeExactly(t, m, nc, M, pr.c(i0, jc), pr.ldc);
    }
}
