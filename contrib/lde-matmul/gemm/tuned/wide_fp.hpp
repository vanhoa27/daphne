// GEMM for float and double when C has some 10 to 100 rows. Included by avx512.hpp
// inside its namespace and target region.
//
// With M rows, an element of B is used only M times. If B lies in L3 or memory,
// packing it first takes a third to half as long as computing with it, and nothing
// is computed meanwhile. So this reads B in place, right from where it is, while
// computing C^T = B^T A^T: elements of B are broadcast and multiplied with vectors
// of the small A^T.
//
// It takes WIDE_KC rows of B at a time and moves along them. Then the hardware
// prefetcher of L2, which follows up to 32 streams, does most of the fetching. It
// matters that it does: lines prefetched by the core itself occupy its 12 fill
// buffers for as long as memory takes to deliver them.
//
// The price is that all sums are loaded and stored every WIDE_KC inner indices:
// 22 products per cycle for float instead of 28.

constexpr size_t WIDE_KC = 32, WIDE_AHEAD_BYTES = 128;

// Whether this beats packing B, by the cycles per element of B, all divided by the
// size of an element. Measured for 17 to 256 rows and B of 1 to 72 MB.
template <typename T> bool wideIsCheaper(const Problem<T> &pr, size_t M) {
    static const size_t FROM_BYTES = explore("GEMM_WIDE_BYTES", 1 << 20);
    const size_t bytesB = pr.K * pr.N * sizeof(T);
    if (pr.transB || bytesB < FROM_BYTES)
        return false;
    // Rows of B a multiple of 4 KiB apart share an L1 set.
    if (pr.ldb * sizeof(T) % 4096 == 0 && M > 64)
        return false;
    const double pack = bytesB < 16 << 20 ? 0.23 : 0.39;
    return double(roundUp(M, Simd<T>::W)) / 88 < double(M) / 110 + pack;
}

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

// T[MR x NV vectors] += B[kc x MR]^T * A^T[kc x NV vectors], or = if accumulate is
// not set. Rows of B are ldb apart. FETCH: prefetch along all of them.
template <typename T, size_t MR, size_t NV, bool FETCH>
[[gnu::always_inline]] inline void wideTile(size_t kc, const T *b, size_t ldb, const T *packedA, T *t, size_t ldt,
                                            bool accumulate) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    typename S::V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = accumulate ? S::load(t + i * ldt + v * W) : S::zero();
    const auto fetch = [](const T *row) __attribute__((always_inline, target(TARGET_ISA))) {
        if constexpr (FETCH)
            _mm_prefetch(reinterpret_cast<const char *>(row) + WIDE_AHEAD_BYTES, _MM_HINT_T1);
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

// T[nc x m] += B[kc x nc]^T * A^T[kc x m] for all tiles, LAST vectors being in the
// last tile of a row. m is a multiple of the vector size.
template <typename T, size_t LAST>
void wideKernel(size_t kc, size_t nc, size_t m, const T *b, size_t ldb, const T *packedA, T *t, bool accumulate) {
    constexpr size_t W = Simd<T>::W, NR = FP_NV * W;
    const size_t tiles = divUp(nc, FP_MR);
    for (size_t r = 0, j = 0; r < tiles; ++r) {
        const size_t mr = (nc - j) / (tiles - r);
        withConstant<FP_MR>(mr, [&]<size_t MR>(Constant<MR>) __attribute__((always_inline, target(TARGET_ISA))) {
            const T *x = b + j;
            T *out = t + j * m;
            if (m <= NR)
                return wideTile<T, MR, LAST, true>(kc, x, ldb, packedA, out, m, accumulate);
            wideTile<T, MR, FP_NV, true>(kc, x, ldb, packedA, out, m, accumulate);
            size_t i = NR;
            for (; i + NR < m; i += NR)
                wideTile<T, MR, FP_NV, false>(kc, x, ldb, packedA + i * kc, out + i, m, accumulate);
            wideTile<T, MR, LAST, false>(kc, x, ldb, packedA + i * kc, out + i, m, accumulate);
        });
        j += mr;
    }
}

template <typename T> struct WideKernels {
    using Fn = void (*)(size_t, size_t, size_t, const T *, size_t, const T *, T *, bool);
    template <size_t... V> static constexpr std::array<Fn, FP_NV> all(std::index_sequence<V...>) {
        return {wideKernel<T, V + 1>...};
    }
    static constexpr auto table = all(std::make_index_sequence<FP_NV>{});
};

struct WideScratch {
    Scratch a, t;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread. B must
// not be transposed.
template <typename T> void wideDriver(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    constexpr size_t W = Simd<T>::W;
    static thread_local WideScratch scratch;
    static const size_t KC = explore("GEMM_WKC", WIDE_KC), SUMS = explore("GEMM_WT", 512 << 10) / sizeof(T);

    const size_t M = i1 - i0, N = j1 - j0, m = roundUp(M, W);
    // The sums have to stay in L2.
    const size_t ncMax = divUp(N, divUp(N * m, SUMS)), kcMax = divUp(pr.K, divUp(pr.K, KC));
    // All of A^T at once, so that it is packed only once.
    T *packedA = scratch.a.get<T>(m * pr.K), *t = scratch.t.get<T>(ncMax * m);
    const Problem<T> swapped = pr.transposed(nullptr, 0);
    for (size_t p0 = 0; p0 < pr.K; p0 += kcMax)
        packBlock(swapped, p0, std::min(kcMax, pr.K - p0), i0, M, FP_NV, packedA + p0 * m);

    const auto kernel = WideKernels<T>::table[(m / W - 1) % FP_NV];
    for (size_t jc = j0; jc < j1; jc += ncMax) {
        const size_t nc = std::min(ncMax, j1 - jc);
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax)
            kernel(std::min(kcMax, pr.K - p0), nc, m, pr.b(p0, jc), pr.ldb, packedA + p0 * m, t, p0 != 0);
        transposeExactly(t, m, nc, M, pr.c(i0, jc), pr.ldc);
    }
}
