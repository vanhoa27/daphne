// GEMM for small products. Included by avx512.hpp inside its namespace and target
// region.
//
// The other drivers prepare something: packed blocks of B, the terms of Winograd's
// inner product, tables of the bits of A. That is lost time if all operands fit L1,
// or if an element of B is only used for a few rows of C. This driver prepares
// nothing. It keeps tiles of C in registers and goes over the rows of B in place.
// Only a transposed B has to be copied.

// How the sums of a tile are formed. W is the number of columns per vector.
template <typename T> struct DirectSums : Simd<T> {
    using S = Simd<T>;
    using typename S::V;
    static V mulAdd(V x, V y, V sum) {
        if constexpr (std::is_floating_point_v<T>)
            return S::fma(x, y, sum);
        else
            return S::add(sum, S::mul(x, y));
    }
};

// Bytes are multiplied as 16-bit numbers, of which only the lower half matters. That
// is half as fast as the packed kernel, but needs no repair, see int8_avx512.hpp.
template <> struct DirectSums<uint8_t> {
    using V = __m512i;
    using Mask = __mmask32;
    static constexpr size_t W = 32;

    static Mask firstLanes(size_t n) { return Mask(0xFFFFFFFFu >> (W - n)); }
    static V zero() { return _mm512_setzero_si512(); }
    static V load(const uint8_t *p, Mask m) { return _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(m, p)); }
    static V load(const uint8_t *p) {
        return _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
    }
    static V broadcast(const uint8_t *p) { return _mm512_set1_epi16(*p); }
    static V add(V x, V y) { return _mm512_add_epi16(x, y); }
    static V mulAdd(V x, V y, V sum) { return _mm512_add_epi16(sum, _mm512_mullo_epi16(x, y)); }
    static void store(uint8_t *p, V v, Mask m) { _mm512_mask_cvtepi16_storeu_epi8(p, m, v); }
    static void store(uint8_t *p, V v) {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), _mm512_cvtepi16_epi8(v));
    }
};

// Copies kc rows of nv vectors, so that they are aligned and next to each other.
template <typename T>
[[gnu::noinline]] const T *copyStrip(size_t kc, size_t nv, const T *b, size_t ldb, typename DirectSums<T>::Mask last) {
    using S = DirectSums<T>;
    static constinit thread_local Scratch scratch;
    T *const copy = scratch.get<T>(kc * nv * S::W), *dst = copy;
    for (size_t p = 0; p < kc; ++p, b += ldb, dst += nv * S::W) {
#pragma GCC unroll 1
        for (size_t v = 0; v + 1 < nv; ++v)
            S::store(dst + v * S::W, S::load(b + v * S::W));
        S::store(dst + (nv - 1) * S::W, S::load(b + (nv - 1) * S::W, last));
    }
    return copy;
}

// C[MR x NV vectors] = A[MR x K] * B[K x NV vectors]. Element (i, p) of A is at
// a[i * rowA + p * stepA]. Only the lanes of last are used in the last vector.
template <typename T, size_t MR, size_t NV, bool FETCH>
void directTile(size_t K, const T *a, size_t rowA, size_t stepA, const T *b, size_t ldb, T *c, size_t ldc,
                typename DirectSums<T>::Mask last, bool accumulate) {
    using S = DirectSums<T>;
    typename S::V sum[MR][NV];
#pragma GCC unroll 8
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 4
        for (size_t v = 0; v < NV; ++v)
            sum[i][v] = S::zero();
    for (size_t p = 0; p < K; ++p, a += stepA, b += ldb) {
        if constexpr (FETCH)
#pragma GCC unroll 4
            for (size_t l = 0; l <= NV; ++l)
                _mm_prefetch(reinterpret_cast<const char *>(b + 4 * ldb) + l * CACHE_LINE, _MM_HINT_T0);
        typename S::V row[NV];
#pragma GCC unroll 4
        for (size_t v = 0; v + 1 < NV; ++v)
            row[v] = S::load(b + v * S::W);
        row[NV - 1] = S::load(b + (NV - 1) * S::W, last);
#pragma GCC unroll 8
        for (size_t i = 0; i < MR; ++i) {
            const auto x = S::broadcast(a + i * rowA);
#pragma GCC unroll 4
            for (size_t v = 0; v < NV; ++v)
                sum[i][v] = S::mulAdd(x, row[v], sum[i][v]);
        }
    }
    if (accumulate) {
        const T *old = c;
#pragma GCC unroll 8
        for (size_t i = 0; i < MR; ++i, old += ldc) {
#pragma GCC unroll 4
            for (size_t v = 0; v + 1 < NV; ++v)
                sum[i][v] = S::add(sum[i][v], S::load(old + v * S::W));
            sum[i][NV - 1] = S::add(sum[i][NV - 1], S::load(old + (NV - 1) * S::W, last));
        }
    }
#pragma GCC unroll 8
    for (size_t i = 0; i < MR; ++i, c += ldc) {
#pragma GCC unroll 4
        for (size_t v = 0; v + 1 < NV; ++v)
            S::store(c + v * S::W, sum[i][v]);
        S::store(c + (NV - 1) * S::W, sum[i][NV - 1], last);
    }
}

// The widest tile in vectors, and the most rows of tiles with 1, 2 and so on vectors.
template <typename T> struct DirectTiles {
    static constexpr size_t NV = 3, MOST_ROWS[NV] = {8, 8, 8};
    template <size_t MR, size_t V, bool, bool FETCH> static constexpr auto tile = directTile<T, MR, V, FETCH>;
};
template <typename T>
    requires std::is_floating_point_v<T>
struct DirectTiles<T> {
    static constexpr size_t NV = 4, MOST_ROWS[NV] = {24, 12, 8, 6};
    // With one vector, a multiply-add that takes its element of A from memory is two
    // micro-operations, unless there is a pointer per row. The compiler makes those.
    static constexpr bool inAssembly(size_t rows, size_t vectors) { return vectors > 1 || rows > 8; }
    template <size_t MR, size_t V, bool BY_COLUMNS, bool FETCH> static constexpr auto choose() {
        if constexpr (inAssembly(MR, V))
            return fpDirectTile<T, MR, V, BY_COLUMNS, FETCH>;
        else
            return directTile<T, MR, V, FETCH>;
    }
    template <size_t MR, size_t V, bool BY_COLUMNS, bool FETCH>
    static constexpr auto tile = choose<MR, V, BY_COLUMNS, FETCH>();
};

template <typename T, bool BY_COLUMNS, bool FETCH> struct DirectKernels {
    using Tiles = DirectTiles<T>;
    using Fn = void (*)(size_t, const T *, size_t, size_t, const T *, size_t, T *, size_t,
                        typename DirectSums<T>::Mask, bool);
    using Rows = std::array<Fn, *std::max_element(Tiles::MOST_ROWS, std::end(Tiles::MOST_ROWS))>;
    template <size_t V, size_t... I> static constexpr Rows rows(std::index_sequence<I...>) {
        return {Tiles::template tile<I + 1, V, BY_COLUMNS, FETCH>...};
    }
    template <size_t... V> static constexpr std::array<Rows, Tiles::NV> all(std::index_sequence<V...>) {
        return {rows<V + 1>(std::make_index_sequence<Tiles::MOST_ROWS[V]>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<Tiles::NV>{});
};

// A pass over C takes a strip of B only so deep that it stays in a fifth of L2, for the next
// rows of C. That is enough, because its rows are fetched into L1 ahead.
inline size_t stripVectors() {
    static const size_t VECTORS = explore("GEMM_STRIP_VECTORS", 3072);
    return VECTORS;
}

// For tiles in assembly, the end of B may not be in the second to last row.
template <typename T> bool endsEarly(size_t N, size_t ldb) {
    return std::is_floating_point_v<T> && N < DirectSums<T>::W && ldb + N < DirectSums<T>::W;
}

// Copying a strip pays off for enough rows of C if the rows of B share few sets of L1, or are
// on more pages than the first TLB has entries. Returns how deep, so that the copy nearly
// fits L1, or 0 for reading in place.
template <typename T> size_t depthOfCopies(size_t M, size_t N, size_t K, size_t ldb) {
    if (!std::is_floating_point_v<T> || M < 24 || K < 32 || endsEarly<T>(N, ldb))
        return 0;
    const size_t depth = std::min(K, stripVectors() / (M < 100 ? 24 : 12)), skip = ldb * sizeof(T);
    const bool collide = skip % 512 == 0, manyPages = depth * skip > 64 << 12;
    return (collide || manyPages) && (M >= 64 || (collide && skip % 2048 == 0)) ? depth : 0;
}

// Tiles for reading N columns of B in place. If those are not in L1, their rows are fetched a
// few steps ahead. They are in L2 most of the time, but the front end is so busy that the
// core does not get far enough ahead by itself. This gains up to 70% for few rows, and costs
// 1 to 4% if B is in L1.
template <typename T> const auto &tilesInPlace(const Problem<T> &pr, size_t N) {
    const bool fetch = !pr.transB && pr.K * N * sizeof(T) > 24 << 10;
    return pr.transA ? (fetch ? DirectKernels<T, true, true>::table : DirectKernels<T, true, false>::table)
                     : (fetch ? DirectKernels<T, false, true>::table : DirectKernels<T, false, false>::table);
}

// The general case of direct() below.
template <typename T>
[[gnu::noinline]] void directStrips(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = DirectSums<T>;
    using Tiles = DirectTiles<T>;
    constexpr size_t W = S::W;
    constexpr bool FLOATS = std::is_floating_point_v<T>;
    const size_t M = i1 - i0, N = j1 - j0;
    const T *a = pr.a(i0, 0), *b = pr.b(0, j0);
    const size_t rowA = pr.transA ? 1 : pr.lda, stepA = pr.transA ? pr.lda : 1;
    size_t ldb = pr.ldb;
    if (pr.transB) {
        static constinit thread_local Scratch scratch;
        ldb = roundUp(N, CACHE_LINE / sizeof(T));
        T *rows = scratch.get<T>(pr.K * ldb);
        transposeExactly(b, pr.ldb, N, pr.K, rows, ldb);
        b = rows;
    }
    const bool narrow = endsEarly<T>(N, ldb);
    const size_t kcCopied = depthOfCopies<T>(M, N, pr.K, ldb);
    const bool copy = kcCopied > 0;
    const auto &near = pr.transA ? DirectKernels<T, true, false>::table : DirectKernels<T, false, false>::table;
    const auto &kernels = copy ? near : tilesInPlace(pr, N);

    // The rows for tiles of 1, 2 and so on vectors. All of them, since the compiler can
    // only do without divisions if the divisors are constants.
    const auto cutRows = [&]<size_t... V>(std::index_sequence<V...>) {
        return std::array{CutWithEvenEnd(M, V == 0 && narrow ? 8 : Tiles::MOST_ROWS[V])...};
    };
    const auto rows = cutRows(std::make_index_sequence<Tiles::NV>{});
    // Rows of B are loaded for every row of tiles, so with many columns the first strip only
    // goes up to a cache line. If C starts like B, it is written in whole lines then, too.
    const size_t toLine = pr.transB ? W : columnsToLine(b, ldb, N, W, Tiles::NV, FLOATS ? 24 : 48);
    const size_t first = toLine < W ? toLine : 0;
    CutWithEvenEnd widths(divUp(N - first, W), Tiles::NV);
    if constexpr (Tiles::NV > 3) {
        // Tiles with up to three vectors may have more rows. Take whatever makes fewer.
        const auto tiles = [&](const CutWithEvenEnd &cut) {
            const size_t parts = cut.parts(), last = rows[cut[parts - 1] - 1].parts();
            return parts == 1 ? last : last + rows[cut[parts - 2] - 1].parts() + (parts - 2) * rows[cut[0] - 1].parts();
        };
        const size_t vectors = divUp(N - first, W);
        const CutWithEvenEnd narrower(vectors, 3);
        if (tiles(narrower) < tiles(widths))
            widths = narrower;
        // Tiles with two vectors have up to 12 rows, so that B is loaded less often. That is
        // faster if the ones with three would not be full: 13 to 21% for 9 to 12 rows, 3 to 7%
        // for 17 to 20 and 33 or 34, if a strip does not stay in L1 anyway.
        const size_t wide = rows[2].parts(), bytesOfB = pr.K * N * sizeof(T);
        if (3 * rows[1].parts() <= 2 * wide && M < 7 * wide && vectors >= 6 && !copy && pr.K > 128 &&
            bytesOfB < 10 << 20)
            widths = CutWithEvenEnd(vectors, 2);
    }
    // If B fits L1 and C does not, C is what has to be loaded. Then go along its rows.
    if (pr.K * roundUp(N, W) * sizeof(T) <= 20 << 10 && M * N * sizeof(T) > 16 << 10 && !narrow) {
        const CutWithEvenEnd &heights = rows[widths[0] - 1];
        for (size_t r = 0, i = 0; r < heights.parts(); i += heights[r++])
            for (size_t w = 0, j = 0, cols; j < N; j += cols) {
                const size_t nv = j < first ? 1 : widths[w++];
                cols = j < first ? first : std::min(N - j, nv * W);
                near[nv - 1][heights[r] - 1](pr.K, a + i * rowA, rowA, stepA, b + j, ldb, pr.c(i0 + i, j0 + j), pr.ldc,
                                             S::firstLanes(cols - (nv - 1) * W), false);
            }
        return;
    }
    for (size_t w = 0, j = 0, cols; j < N; j += cols) {
        const size_t nv = j < first ? 1 : widths[w++];
        cols = j < first ? first : std::min(N - j, nv * W);
        const CutWithEvenEnd &heights = rows[nv - 1];
        const size_t down = heights.parts();
        const auto last = S::firstLanes(cols - (nv - 1) * W);
        // B is read once per row of tiles. So the columns of one tile are computed for
        // all rows, and only so deep that these rows of B stay in a near cache.
        const bool onePass = down == 1 || (!copy && pr.K * nv <= stripVectors());
        const size_t kcMax = onePass ? pr.K : evenPart(pr.K, copy ? kcCopied : divide(stripVectors(), nv));
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            const T *strip = b + p0 * ldb + j;
            size_t skip = ldb;
            if constexpr (FLOATS)
                if (copy) {
                    strip = copyStrip(kc, nv, strip, ldb, last);
                    skip = nv * W;
                }
            for (size_t r = 0, i = 0; r < down; ++r) {
                const size_t mr = heights[r];
                kernels[nv - 1][mr - 1](kc, a + i * rowA + p0 * stepA, rowA, stepA, strip, skip, pr.c(i0 + i, j0 + j),
                                        pr.ldc, last, p0 != 0);
                i += mr;
            }
        }
    }
}

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread. Small products are
// done here if they take a single pass over a single strip of B, because the general case
// spends 50 to 100 cycles on its preparations, and a tile takes as little as 30.
template <typename T> void direct(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = DirectSums<T>;
    using Tiles = DirectTiles<T>;
    const size_t M = i1 - i0, N = j1 - j0, nv = divUp(N, S::W);
    if (pr.transB || nv > Tiles::NV)
        return directStrips(pr, i0, i1, j0, j1);
    // For 7 or 8 rows, two strips of two vectors take a tile each. One of four takes two, and
    // loads B twice, which costs 15% if that is not in L1.
    if (nv == 4 && (M == 7 || M == 8) && pr.K * N * sizeof(T) > 32 << 10) {
        direct(pr, i0, i1, j0, j0 + 2 * S::W);
        return direct(pr, i0, i1, j0 + 2 * S::W, j1);
    }
    const auto &kernels = tilesInPlace(pr, N)[nv - 1];
    const size_t rowA = pr.transA ? 1 : pr.lda, stepA = pr.transA ? pr.lda : 1;
    const size_t most = endsEarly<T>(N, pr.ldb) ? 8 : Tiles::MOST_ROWS[nv - 1];
    const auto last = S::firstLanes(N - (nv - 1) * S::W);
    if (M <= most)
        return kernels[M - 1](pr.K, pr.a(i0, 0), rowA, stepA, pr.b(0, j0), pr.ldb, pr.c(i0, j0), pr.ldc, last, false);
    if (pr.K * nv > stripVectors() || depthOfCopies<T>(M, N, pr.K, pr.ldb))
        return directStrips(pr, i0, i1, j0, j1);
    for (size_t i = i0, mr; i < i1; i += mr) {
        // The last two are even.
        const size_t left = i1 - i;
        mr = left >= 2 * most ? most : left > most ? divUp(left, 2) : left;
        kernels[mr - 1](pr.K, pr.a(i, 0), rowA, stepA, pr.b(0, j0), pr.ldb, pr.c(i, j0), pr.ldc, last, false);
    }
}
