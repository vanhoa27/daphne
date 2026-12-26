// GEMM when C has few columns and A is stored by rows. Included by avx512.hpp
// inside its namespace and target region.
//
// The other kernels compute whole vectors of C, which are mostly empty if C has 8
// columns or one. Here vectors run along the inner index instead: every element
// of C is a dot product of a row of A, read in place, and a column of B, packed so
// that the kernel reads it front to back. All lanes do useful work, and the sums
// of the lanes are added up at the end.

// Rows in a tile for so many columns: the sums, a vector per row of A and one of B
// have to fit 32 registers, and 8 sums keep both multiply-add ports busy.
constexpr size_t DOT_COLUMNS = 8, DOT_AHEAD_BYTES = 256;
constexpr size_t dotRows(size_t columns) {
    constexpr size_t ROWS[DOT_COLUMNS + 1] = {0, 8, 8, 6, 5, 4, 4, 3, 3};
    return ROWS[columns];
}

template <typename T>
[[gnu::always_inline]] inline typename Simd<T>::V multiplyAdd(typename Simd<T>::V x, typename Simd<T>::V y,
                                                              typename Simd<T>::V sum) {
    using S = Simd<T>;
    if constexpr (std::is_floating_point_v<T>)
        return S::fma(x, y, sum);
    else
        return S::add(sum, S::mul(x, y));
}

inline __m512i asInteger(__m512 x) { return _mm512_castps_si512(x); }
inline __m512i asInteger(__m512d x) { return _mm512_castpd_si512(x); }
inline __m512i asInteger(__m512i x) { return x; }
template <typename T> inline typename Simd<T>::V fromInteger(__m512i x) {
    if constexpr (std::is_same_v<T, float>)
        return _mm512_castsi512_ps(x);
    else if constexpr (std::is_same_v<T, double>)
        return _mm512_castsi512_pd(x);
    else
        return x;
}

// Lane j of the result, j < 8, is the sum of all lanes of x[j]. That is 3 uops per
// sum instead of the 8 for one at a time.
template <typename T> [[gnu::always_inline]] inline typename Simd<T>::V sumsOfLanes(const typename Simd<T>::V (&x)[8]) {
    using S = Simd<T>;
    using V = typename S::V;
    const auto add = [](__m512i u, __m512i v) __attribute__((always_inline, target(TARGET_ISA))) {
        return S::add(fromInteger<T>(u), fromInteger<T>(v));
    };
    // Adds neighbours within 128 bits, until every such lane has one sum each for
    // two or four of the inputs.
    const auto pairs = [&](V u, V v) __attribute__((always_inline, target(TARGET_ISA))) {
        const __m512i a = asInteger(u), b = asInteger(v);
        return sizeof(T) == 4 ? add(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b))
                              : add(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    };
    const auto quads = [&](V u, V v) __attribute__((always_inline, target(TARGET_ISA))) {
        const __m512i a = asInteger(u), b = asInteger(v);
        return add(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    };
    const auto lanes = [&](V u, V v) __attribute__((always_inline, target(TARGET_ISA))) {
        const __m512i a = asInteger(u), b = asInteger(v);
        return add(_mm512_shuffle_i64x2(a, b, 0x88), _mm512_shuffle_i64x2(a, b, 0xDD));
    };
    const V p0 = pairs(x[0], x[1]), p1 = pairs(x[2], x[3]), p2 = pairs(x[4], x[5]), p3 = pairs(x[6], x[7]);
    if constexpr (sizeof(T) == 4) {
        const V half = lanes(quads(p0, p1), quads(p2, p3));
        return lanes(half, half);
    } else {
        return lanes(lanes(p0, p1), lanes(p2, p3));
    }
}

// C[R x N] = A[R x kc] * B[kc x N], or += if add is set. packedB has N vectors, one
// per column, for every W inner indices. Prefetches further along these rows of A
// into L1, and the R rows after them into L2.
template <typename T, size_t R, size_t N>
void dotKernel(size_t kc, const T *a, size_t lda, const T *packedB, T *c, size_t ldc, bool add) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    typename S::V sums[R][N];
#pragma GCC unroll 8
    for (size_t i = 0; i < R; ++i)
#pragma GCC unroll 8
        for (size_t j = 0; j < N; ++j)
            sums[i][j] = S::zero();
    const auto step = [&](auto... mask) __attribute__((always_inline, target(TARGET_ISA))) {
        typename S::V rows[R];
#pragma GCC unroll 8
        for (size_t i = 0; i < R; ++i) {
            rows[i] = S::load(a + i * lda, mask...);
            _mm_prefetch(reinterpret_cast<const char *>(a + (R + i) * lda), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char *>(a + i * lda) + DOT_AHEAD_BYTES, _MM_HINT_T0);
        }
#pragma GCC unroll 8
        for (size_t j = 0; j < N; ++j) {
            const auto column = S::load(packedB + j * W);
#pragma GCC unroll 8
            for (size_t i = 0; i < R; ++i)
                sums[i][j] = multiplyAdd<T>(rows[i], column, sums[i][j]);
        }
    };
    for (; kc >= W; kc -= W, a += W, packedB += N * W)
        step();
    if (kc)
        step(S::firstLanes(kc));

    typename S::V group[8];
    if constexpr (N >= 4) {
        const auto columns = S::firstLanes(N);
#pragma GCC unroll 8
        for (size_t i = 0; i < R; ++i, c += ldc) {
#pragma GCC unroll 8
            for (size_t j = 0; j < 8; ++j)
                group[j] = j < N ? sums[i][j < N ? j : 0] : S::zero();
            const auto r = sumsOfLanes<T>(group);
            S::store(c, add ? S::add(r, S::load(c, columns)) : r, columns);
        }
    } else {
        alignas(64) T column[W];
#pragma GCC unroll 8
        for (size_t j = 0; j < N; ++j) {
#pragma GCC unroll 8
            for (size_t i = 0; i < 8; ++i)
                group[i] = i < R ? sums[i < R ? i : 0][j] : S::zero();
            S::store(column, sumsOfLanes<T>(group));
#pragma GCC unroll 8
            for (size_t i = 0; i < R; ++i)
                c[i * ldc + j] = add ? c[i * ldc + j] + column[i] : column[i];
        }
    }
}

template <typename T> struct DotKernels {
    using Fn = void (*)(size_t, const T *, size_t, const T *, T *, size_t, bool);
    static constexpr size_t ROWS = 8;
    template <size_t N, size_t... R> static constexpr std::array<Fn, ROWS> byRows(std::index_sequence<R...>) {
        return {(R < dotRows(N) ? dotKernel<T, std::min(R + 1, dotRows(N)), N> : nullptr)...};
    }
    template <size_t... N>
    static constexpr std::array<std::array<Fn, ROWS>, DOT_COLUMNS> all(std::index_sequence<N...>) {
        return {byRows<N + 1>(std::make_index_sequence<ROWS>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<DOT_COLUMNS>{});
};

// Packs kc x nc of op(B), nc <= 8: a vector per column for every W inner indices.
template <typename T> void packColumns(const Problem<T> &pr, size_t p0, size_t kc, size_t j, size_t nc, T *dst) {
    using L = Lanes<sizeof(T)>;
    constexpr size_t W = Simd<T>::W;
    for (size_t p = 0; p < kc; p += W, dst += nc * W) {
        const size_t depth = std::min(W, kc - p);
        if (pr.transB) {
            const auto mask = Simd<T>::firstLanes(depth);
            for (size_t c = 0; c < nc; ++c)
                L::store(dst + c * W, L::load(pr.b(p0 + p, j + c), mask));
        } else {
            const auto mask = Simd<T>::firstLanes(nc);
            typename L::V r[W];
            for (size_t x = 0; x < W; ++x)
                r[x] = x < depth ? L::load(pr.b(p0 + p + x, j), mask) : L::zero();
            transposeTile(r);
            for (size_t c = 0; c < nc; ++c)
                L::store(dst + c * W, r[c]);
        }
    }
}

// The same for bytes, modulo 256. As in int8_avx512.hpp, B is split into b' and
// flags. packedB has N + 1 vectors for every 64 inner indices: b' of each column,
// and then one with a byte per inner index, whose bit j is the flag of column j.
constexpr size_t dotRowsOfBytes(size_t columns) {
    constexpr size_t ROWS[DOT_COLUMNS + 1] = {0, 8, 6, 5, 4, 3, 3, 3, 2};
    return ROWS[columns];
}

template <size_t R, size_t N>
void dotKernelOfBytes(size_t kc, const uint8_t *a, size_t lda, const uint8_t *packedB, uint8_t *c, size_t ldc,
                      bool add) {
    __m512i sums[R][N], flips[R];
#pragma GCC unroll 8
    for (size_t i = 0; i < R; ++i) {
        flips[i] = _mm512_setzero_si512();
#pragma GCC unroll 8
        for (size_t j = 0; j < N; ++j)
            sums[i][j] = _mm512_setzero_si512();
    }
    const __m512i one = _mm512_set1_epi8(1);
    const auto step = [&](__mmask64 valid) __attribute__((always_inline, target(TARGET_ISA))) {
        __m512i rows[R];
        const __m512i flags = _mm512_load_si512(packedB + N * 64);
#pragma GCC unroll 8
        for (size_t i = 0; i < R; ++i) {
            rows[i] =
                valid == ~uint64_t(0) ? _mm512_loadu_si512(a + i * lda) : _mm512_maskz_loadu_epi8(valid, a + i * lda);
            _mm_prefetch(reinterpret_cast<const char *>(a + (R + i) * lda), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char *>(a + i * lda) + DOT_AHEAD_BYTES, _MM_HINT_T0);
            // All ones where a is odd.
            const __m512i odd = _mm512_sub_epi8(_mm512_setzero_si512(), _mm512_and_si512(rows[i], one));
            flips[i] = _mm512_ternarylogic_epi32(flips[i], odd, flags, 0x78); // ^= odd & flags
        }
#pragma GCC unroll 8
        for (size_t j = 0; j < N; ++j) {
            const __m512i column = _mm512_load_si512(packedB + j * 64);
#pragma GCC unroll 8
            for (size_t i = 0; i < R; ++i)
                sums[i][j] = _mm512_add_epi16(sums[i][j], _mm512_maddubs_epi16(rows[i], column));
        }
    };
    for (; kc >= 64; kc -= 64, a += 64, packedB += (N + 1) * 64)
        step(~uint64_t(0));
    if (kc)
        step(firstBytes(kc));

    const __mmask8 columns = __mmask8(0xFF >> (8 - N));
#pragma GCC unroll 8
    for (size_t i = 0; i < R; ++i, c += ldc) {
        __m512i group[8];
#pragma GCC unroll 8
        for (size_t j = 0; j < 8; ++j)
            group[j] = j < N ? _mm512_madd_epi16(sums[i][j < N ? j : 0], _mm512_set1_epi16(1)) : _mm512_setzero_si512();
        __m128i r = _mm256_cvtepi32_epi8(_mm512_castsi512_si256(sumsOfLanes<uint32_t>(group)));
        // The parity of each bit over all bytes.
        const __m256i half = _mm256_xor_si256(_mm512_castsi512_si256(flips[i]), _mm512_extracti64x4_epi64(flips[i], 1));
        const __m128i quarter = _mm_xor_si128(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
        uint64_t bits = _mm_cvtsi128_si64(quarter) ^ _mm_extract_epi64(quarter, 1);
        bits ^= bits >> 32;
        bits ^= bits >> 16;
        bits ^= bits >> 8;
        r = _mm_mask_add_epi8(r, __mmask16(bits & 0xFF), r, _mm_set1_epi8(-128));
        if (add)
            r = _mm_add_epi8(r, _mm_maskz_loadu_epi8(columns, c));
        _mm_mask_storeu_epi8(c, columns, r);
    }
}

inline void packColumnsOfBytes(const Problem<uint8_t> &pr, size_t p0, size_t kc, size_t j, size_t nc, uint8_t *dst) {
    const __m512i top = _mm512_set1_epi8(-128);
    for (size_t p = 0; p < kc; p += 64, dst += (nc + 1) * 64) {
        const size_t depth = std::min<size_t>(64, kc - p);
        if (pr.transB) {
            for (size_t c = 0; c < nc; ++c)
                _mm512_store_si512(dst + c * 64, _mm512_maskz_loadu_epi8(firstBytes(depth), pr.b(p0 + p, j + c)));
        } else {
            if (depth < 64)
                std::fill_n(dst, nc * 64, 0);
            transposeBytes(pr.b(p0 + p, j), pr.ldb, depth, nc, dst, 64);
        }
        __m512i flags = _mm512_setzero_si512();
        for (size_t c = nc; c-- > 0;) {
            const __m512i x = _mm512_load_si512(dst + c * 64), twice = _mm512_add_epi8(x, x);
            _mm512_store_si512(dst + c * 64, choose(top, twice, x));
            // Shifts the flags so far to the left and appends the one in bit 7.
            const __m512i flag =
                _mm512_and_si512(_mm512_srli_epi16(_mm512_xor_si512(x, twice), 7), _mm512_set1_epi8(1));
            flags = _mm512_or_si512(_mm512_add_epi8(flags, flags), flag);
        }
        _mm512_store_si512(dst + nc * 64, flags);
    }
}

using DotKernelOfBytes = void (*)(size_t, const uint8_t *, size_t, const uint8_t *, uint8_t *, size_t, bool);
template <size_t N, size_t... R>
constexpr std::array<DotKernelOfBytes, sizeof...(R)> dotKernelsByRows(std::index_sequence<R...>) {
    return {(R < dotRowsOfBytes(N) ? dotKernelOfBytes<std::min(R + 1, dotRowsOfBytes(N)), N> : nullptr)...};
}
template <size_t... N>
constexpr std::array<std::array<DotKernelOfBytes, 8>, sizeof...(N)> dotKernelsOfBytes(std::index_sequence<N...>) {
    return {dotKernelsByRows<N + 1>(std::make_index_sequence<8>{})...};
}
template <> struct DotKernels<uint8_t> {
    static constexpr auto table = dotKernelsOfBytes(std::make_index_sequence<DOT_COLUMNS>{});
};

struct DotScratch {
    Scratch b;
};

// A single column of B whose elements are next to each other. It could as well be the
// row of a transposed B, and is packed as fast.
template <typename T> bool contiguousColumn(const Problem<T> &pr, size_t N) {
    return N == 1 && !pr.transB && pr.ldb == 1;
}

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread. A must
// not be transposed.
template <typename T> void fewColumns(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    if (contiguousColumn(pr, j1 - j0)) {
        Problem<T> asRow = pr;
        asRow.transB = true;
        asRow.ldb = pr.K;
        return fewColumns(asRow, i0, i1, j0, j1);
    }
    constexpr bool BYTES = sizeof(T) == 1;
    constexpr size_t W = 64 / sizeof(T);
    static constinit thread_local DotScratch scratch;
    static const size_t L2 = explore("GEMM_DOTL2", 128 << 10) / sizeof(T);

    const size_t N = j1 - j0, groups = divUp(N, DOT_COLUMNS), ncMax = divUp(N, groups);
    const size_t mrMax = BYTES ? dotRowsOfBytes(ncMax) : dotRows(ncMax), vectors = N + (BYTES ? groups : 0);
    const size_t kcMax = roundUp(evenPart(pr.K, std::max(W, divide(L2, vectors))), W);
    T *packedB = scratch.b.get<T>(kcMax * vectors);
    for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
        const size_t kc = std::min(kcMax, pr.K - p0), padded = roundUp(kc, W);
        // Where a group of columns starts, counted in columns or vectors.
        const auto columnOf = [&](size_t g) { return divide(N * g, groups); };
        const auto packedOf = [&](size_t g) { return packedB + (columnOf(g) + (BYTES ? g : 0)) * padded; };
        for (size_t g = 0; g < groups; ++g) {
            if constexpr (BYTES)
                packColumnsOfBytes(pr, p0, kc, j0 + columnOf(g), columnOf(g + 1) - columnOf(g), packedOf(g));
            else
                packColumns(pr, p0, kc, j0 + columnOf(g), columnOf(g + 1) - columnOf(g), packedOf(g));
        }
        const size_t tiles = divUp(i1 - i0, mrMax);
        const EvenCut heights(i1 - i0, tiles);
        // Every group of columns needs all rows of A. So many of them stay in L2 for the next group.
        static const size_t ROWS = explore("GEMM_DOTROWS", 256 << 10) / sizeof(T);
        const size_t tilesAtOnce = groups == 1 ? tiles : std::max(divide(ROWS, kc * mrMax), size_t(1));
        for (size_t first = 0, top = i0, bottom = i0; first < tiles; first += tilesAtOnce, top = bottom)
            // A tile loads more of B than of A, so a group of columns stays in L1.
            for (size_t g = 0; g < groups; ++g) {
                bottom = top;
                for (size_t r = first; r < std::min(first + tilesAtOnce, tiles); ++r) {
                    const size_t mr = heights[r];
                    DotKernels<T>::table[columnOf(g + 1) - columnOf(g) - 1][mr - 1](
                        kc, pr.a(bottom, p0), pr.lda, packedOf(g), pr.c(bottom, j0 + columnOf(g)), pr.ldc, p0 != 0);
                    bottom += mr;
                }
            }
    }
}
