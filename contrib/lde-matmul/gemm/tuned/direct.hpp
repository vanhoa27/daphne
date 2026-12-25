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
template <typename T, size_t MR, size_t NV>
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

// The widest tile in vectors, the most rows of tiles with 1, 2 and so on vectors, and how
// deep a strip of B may be to stay in L1.
template <typename T> struct DirectTiles {
    static constexpr size_t NV = 3, MOST_ROWS[NV] = {8, 8, 8}, KC = 100;
    template <size_t MR, size_t V, bool> static constexpr auto tile = directTile<T, MR, V>;
};
template <typename T>
    requires std::is_floating_point_v<T>
struct DirectTiles<T> {
    static constexpr size_t NV = 4, MOST_ROWS[NV] = {24, 12, 8, 6}, KC = 128;
    // With one vector, a multiply-add that takes its element of A from memory is two
    // micro-operations, unless there is a pointer per row. The compiler makes those.
    static constexpr bool inAssembly(size_t rows, size_t vectors) { return vectors > 1 || rows > 8; }
    template <size_t MR, size_t V, bool BY_COLUMNS> static constexpr auto choose() {
        if constexpr (inAssembly(MR, V))
            return fpDirectTile<T, MR, V, BY_COLUMNS>;
        else
            return directTile<T, MR, V>;
    }
    template <size_t MR, size_t V, bool BY_COLUMNS> static constexpr auto tile = choose<MR, V, BY_COLUMNS>();
};

template <typename T, bool BY_COLUMNS> struct DirectKernels {
    using Tiles = DirectTiles<T>;
    using Fn = void (*)(size_t, const T *, size_t, size_t, const T *, size_t, T *, size_t,
                        typename DirectSums<T>::Mask, bool);
    using Rows = std::array<Fn, *std::max_element(Tiles::MOST_ROWS, std::end(Tiles::MOST_ROWS))>;
    template <size_t V, size_t... I> static constexpr Rows rows(std::index_sequence<I...>) {
        return {Tiles::template tile<I + 1, V, BY_COLUMNS>...};
    }
    template <size_t... V> static constexpr std::array<Rows, Tiles::NV> all(std::index_sequence<V...>) {
        return {rows<V + 1>(std::make_index_sequence<Tiles::MOST_ROWS[V]>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<Tiles::NV>{});
};

// How deep a strip of 1, 2 and so on vectors may be to take three quarters of L1.
constexpr size_t DEPTH_IN_PLACE[] = {192, 128, 96, 76};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void direct(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = DirectSums<T>;
    using Tiles = DirectTiles<T>;
    constexpr size_t W = S::W;
    constexpr bool FLOATS = std::is_floating_point_v<T>;
    const size_t M = i1 - i0, N = j1 - j0;
    const auto &kernels = pr.transA ? DirectKernels<T, true>::table : DirectKernels<T, false>::table;
    const T *a = pr.a(i0, 0), *b = pr.b(0, j0);
    const size_t rowA = pr.transA ? 1 : pr.lda, stepA = pr.transA ? pr.lda : 1;
    size_t ldb = pr.ldb;
    // For the tiles in assembly, the end of B may not be in the second to last row.
    const bool narrow = FLOATS && N < W && pr.ldb + N < W;

    // A single tile: the rest of this function would take a third of the time.
    if (const size_t nv = divUp(N, W); !pr.transB && nv <= Tiles::NV && M <= (narrow ? 8 : Tiles::MOST_ROWS[nv - 1]))
        return kernels[nv - 1][M - 1](pr.K, a, rowA, stepA, b, ldb, pr.c(i0, j0), pr.ldc,
                                      S::firstLanes(N - (nv - 1) * W), false);

    if (pr.transB) {
        static constinit thread_local Scratch scratch;
        ldb = roundUp(N, CACHE_LINE / sizeof(T));
        T *rows = scratch.get<T>(pr.K * ldb);
        transposeExactly(b, pr.ldb, N, pr.K, rows, ldb);
        b = rows;
    }
    // The rows for tiles of 1, 2 and so on vectors. All of them, since the compiler can
    // only do without divisions if the divisors are constants.
    const auto cutRows = [&]<size_t... V>(std::index_sequence<V...>) {
        return std::array{CutWithEvenEnd(M, V == 0 && narrow ? 8 : Tiles::MOST_ROWS[V])...};
    };
    const auto rows = cutRows(std::make_index_sequence<Tiles::NV>{});
    CutWithEvenEnd widths(divUp(N, W), Tiles::NV);
    if constexpr (Tiles::NV > 3) {
        // Tiles with up to three vectors may have more rows. Take whatever makes fewer.
        const auto tiles = [&](const CutWithEvenEnd &cut) {
            const size_t parts = cut.parts(), last = rows[cut[parts - 1] - 1].parts();
            return parts == 1 ? last : last + rows[cut[parts - 2] - 1].parts() + (parts - 2) * rows[cut[0] - 1].parts();
        };
        const CutWithEvenEnd narrower(divUp(N, W), 3);
        if (tiles(narrower) < tiles(widths))
            widths = narrower;
    }
    for (size_t w = 0, j = 0; w < widths.parts(); ++w) {
        const size_t nv = widths[w], cols = std::min(N - j, nv * W);
        const CutWithEvenEnd &heights = rows[nv - 1];
        const size_t down = heights.parts();
        const auto last = S::firstLanes(cols - (nv - 1) * W);
        // B is read once per row of tiles. So the columns of one tile are computed for
        // all rows, and only so deep that these rows of B stay in L1. In place, a strip
        // has a line more per row, since it hardly ever starts at one.
        //
        // With enough rows of C, copying a strip pays off: first if its rows share few
        // sets of L1, or are on more pages than the first TLB has entries. Later also
        // just to go deeper and save a pass over C.
        static const size_t KC = explore("GEMM_DKC", Tiles::KC);
        const size_t block = std::min(pr.K, KC), inPlace = FLOATS ? std::min(KC, DEPTH_IN_PLACE[nv - 1]) : KC;
        const bool conflicts = (ldb * sizeof(T) % 512 == 0 && block >= 32) || block * ldb * sizeof(T) > 64 << 12;
        const bool copy = FLOATS && !narrow && ((M >= 24 && conflicts) || (M >= 64 && block > inPlace));
        const size_t kcMax = copy ? evenPart(pr.K, KC) : down == 1 ? pr.K : evenPart(pr.K, inPlace);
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
        j += nv * W;
    }
}
