// GEMM for float and double when C has a few dozen rows. Included once per
// instruction set, inside its namespace and target region.
//
// With M rows, an element of B is used only M times. Packing B before computing
// with it then takes half as long as computing, all of it spent waiting for
// memory. So here the kernel copies the next part of B while it computes with the
// current one. That needs loads and stores, but no arithmetic.
//
// It computes C^T = B^T A^T: elements of B are broadcast and multiplied with
// vectors of the small A^T. B is copied as it is, KC rows by a strip of a few cache
// lines, so a row of a strip is just that many loads and stores.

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

// Columns of B in a strip: three cache lines, and a multiple of FP_MR.
template <typename T> constexpr size_t WIDE_STRIP = 3 * CACHE_LINE / sizeof(T);

// Copies KC rows of B by one strip after the other, a row at a time.
template <typename T> struct StripMover {
    const T *row, *ahead; // next row to copy, and the one to prefetch then
    T *to;
    size_t ldb, rows, depth, aheadLeft, stripsLeft; // rows left in this strip

    // One row, and prefetches for one further on.
    [[gnu::always_inline]] void move() {
        using S = Simd<T>;
#pragma GCC unroll 8
        for (size_t v = 0; v < WIDE_STRIP<T> / S::W; ++v)
            S::store(to + v * S::W, S::load(row + v * S::W));
#pragma GCC unroll 4
        for (size_t l = 0; l < 4; ++l)
            _mm_prefetch(reinterpret_cast<const char *>(ahead) + l * CACHE_LINE - (l == 3), _MM_HINT_T0);
        row += ldb;
        to += WIDE_STRIP<T>;
        ahead += ldb;
        if (--aheadLeft == 0) {
            aheadLeft = depth;
            ahead += WIDE_STRIP<T> - depth * ldb;
        }
        --rows;
    }
};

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
// not set. B is a strip. Moves a row of the next strip every 4 * pause steps.
template <typename T, size_t MR, size_t NV>
[[gnu::noinline]] void wideTile(size_t kc, const T *b, const T *packedA, T *t, size_t ldt, bool accumulate,
                                StripMover<T> &mover, size_t pause) {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr size_t W = S::W;
    V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = accumulate ? S::load(t + i * ldt + v * W) : S::zero();
    StripMover<T> next = mover;
    size_t wait = pause;
    for (; kc >= 4; kc -= 4, b += 4 * WIDE_STRIP<T>, packedA += 4 * NV * W) {
#pragma GCC unroll 4
        for (size_t p = 0; p < 4; ++p)
            wideStep<T, MR, NV>(b + p * WIDE_STRIP<T>, packedA + p * NV * W, acc);
        if (--wait == 0) {
            wait = pause;
            if (next.rows)
                next.move();
        }
    }
    mover = next;
    for (; kc; --kc, b += WIDE_STRIP<T>, packedA += NV * W)
        wideStep<T, MR, NV>(b, packedA, acc);
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            S::store(t + i * ldt + v * W, acc[i][v]);
}

template <typename T> struct WideKernels {
    using Fn = void (*)(size_t, const T *, const T *, T *, size_t, bool, StripMover<T> &, size_t);
    template <size_t V, size_t... I> static constexpr std::array<Fn, FP_MR> byRows(std::index_sequence<I...>) {
        return {wideTile<T, I + 1, V>...};
    }
    template <size_t... V> static constexpr std::array<std::array<Fn, FP_MR>, FP_NV> all(std::index_sequence<V...>) {
        return {byRows<V + 1>(std::make_index_sequence<FP_MR>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<FP_NV>{});
};

struct WideScratch {
    Scratch a, t, strips;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread. B must
// not be transposed.
template <typename T> void wideDriver(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = Simd<T>;
    constexpr size_t W = S::W, NR = FP_NV * W, WIDTH = WIDE_STRIP<T>;
    static thread_local WideScratch scratch;
    static const size_t BYTES = explore("GEMM_WL2", 256 << 10), DISTANCE = explore("GEMM_WAHEAD", 16);

    const size_t M = i1 - i0, N = j1 - j0, m = roundUp(M, W), KC = std::max<size_t>(64, BYTES / sizeof(T) / m);
    const size_t kcMax = divUp(pr.K, divUp(pr.K, KC)), tilesOfRows = divUp(m, NR);
    T *packedA = scratch.a.get<T>(m * kcMax), *t = scratch.t.get<T>(N * m);
    T *strips = scratch.strips.get<T>(2 * kcMax * WIDTH);
    const Problem<T> swapped = pr.transposed(nullptr, 0);
    // Whole strips are moved ahead of time, a narrower one at the end is not.
    const size_t whole = N / WIDTH;

    for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
        const size_t kc = std::min(kcMax, pr.K - p0);
        packBlock(swapped, p0, kc, i0, M, FP_NV, packedA);
        for (size_t s = 0; s < divUp(N, WIDTH); ++s) {
            const size_t left = s * WIDTH, width = std::min(WIDTH, N - left), tiles = divUp(width, FP_MR);
            T *strip = strips + s % 2 * kcMax * WIDTH, *nextStrip = strips + (s + 1) % 2 * kcMax * WIDTH;
            if (s == 0 || s >= whole)
                for (size_t p = 0; p < kc; ++p)
                    for (size_t v = 0; v < divUp(width, W); ++v)
                        S::store(strip + p * WIDTH + v * W,
                                 S::load(pr.b(p0 + p, j0 + left + v * W), S::firstLanes(std::min(W, width - v * W))));
            StripMover<T> mover{};
            if (s + 1 < whole) {
                const size_t distance = std::min(DISTANCE, kc - 1);
                mover = {pr.b(p0, j0 + left + WIDTH), pr.b(p0 + distance, j0 + left + WIDTH), nextStrip, pr.ldb, kc, kc,
                         kc - distance, 0};
            }
            const size_t pause = std::max<size_t>(1, tiles * tilesOfRows / 4);
            for (size_t i = 0; i < m; i += NR)
                for (size_t r = 0, j = 0; r < tiles; ++r) {
                    const size_t mr = (width - j) / (tiles - r), vectors = std::min(FP_NV, (m - i) / W);
                    WideKernels<T>::table[vectors - 1][mr - 1](kc, strip + j, packedA + i * kc, t + (left + j) * m + i, m,
                                                               p0 != 0, mover, pause);
                    j += mr;
                }
            while (mover.rows)
                mover.move();
        }
    }
    transposeExactly(t, m, N, M, pr.c(i0, j0), pr.ldc);
}
