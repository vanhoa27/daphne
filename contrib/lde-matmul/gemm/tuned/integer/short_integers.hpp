// GEMM for 4- and 8-byte integers whose values fit 16 bits. Included by avx512.hpp inside its
// namespace and target region.
//
// vpmaddwd multiplies 32 pairs of 16-bit numbers and adds neighbours. With the addition to a
// sum, that is 32 products per cycle, against 12.8 with 32-bit and 5.3 with 64-bit
// multiplications, even with Winograd's trick. So it is worth looking at the operands first.
// That ends at the first element that is too large, which is one of the first few if values
// come from the whole range.
//
// All elements of a tile are looked at before anything is computed. Doing it block by block
// while packing would save 3 to 15% of the time, but a large element at the very end could
// then cost almost everything done so far.
//
// The sums have 32 bits. For 4-byte elements they only need to be right modulo 2^32, which
// they always are. For 8-byte elements they must not overflow, which limits the depth.

constexpr size_t SHORT_MR = 6, SHORT_NV = 4, SHORT_NR = SHORT_NV * 16;

// Finds the magnitudes of rows x cols elements: x, or -1 - x if it is negative. Returns all
// their bits combined. Stops early once some do not fit 15 bits.
template <typename T> uint64_t magnitudeBits(const T *x, size_t skip, size_t rows, size_t cols) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    const auto last = S::firstLanes(cols - (cols - 1) / W * W);
    uint64_t bits = 0;
    for (size_t i = 0; i < rows && bits >> 15 == 0; ++i, x += skip) {
        __m512i sum = _mm512_setzero_si512();
        // sum | (x ^ sign)
        const auto combine = [&](__m512i v) __attribute__((always_inline, target(TARGET_ISA))) {
            const __m512i sign = sizeof(T) == 4 ? _mm512_srai_epi32(v, 31) : _mm512_srai_epi64(v, 63);
            sum = _mm512_ternarylogic_epi32(sum, v, sign, 0xF6);
        };
        size_t j = 0;
        for (; j + W < cols; j += W)
            combine(S::load(x + j));
        combine(S::load(x + j, last));
        bits |= sizeof(T) == 4 ? uint32_t(_mm512_reduce_or_epi32(sum)) : uint64_t(_mm512_reduce_or_epi64(sum));
    }
    return bits;
}

// How many inner indices a sum may cover for an M x N part of the product. Returns 0 if some
// element of its operands is too large, or if this way would not pay off for its shape:
// narrowing and packing both operands takes a certain number of products to make up for.
// Fitted to 5000 shapes per type.
template <typename T> size_t shortDepth(const Problem<T> &pr, size_t i0, size_t j0, size_t M, size_t N) {
    static const size_t PRODUCTS = explore("GEMM_SHORTFROM", sizeof(T) == 4 ? 32768 : 8192);
    constexpr size_t LEAST_SIDE = sizeof(T) == 4 ? 8 : 5, LEAST_DEPTH = 32;
    if (M * N * pr.K < PRODUCTS || std::min(M, N) < (PRODUCTS ? LEAST_SIDE : 1))
        return 0;
    const auto bitsOf = [](const T *first, size_t skip, bool trans, size_t rows, size_t cols) {
        // Large elements usually show in the first few.
        const uint64_t start = magnitudeBits(first, skip, 1, std::min<size_t>(trans ? rows : cols, 16));
        return start >> 15 ? start
               : trans     ? magnitudeBits(first, skip, cols, rows)
                           : magnitudeBits(first, skip, rows, cols);
    };
    const uint64_t inA = bitsOf(pr.a(i0, 0), pr.lda, pr.transA, M, pr.K);
    if (inA >> 15)
        return 0;
    const uint64_t inB = bitsOf(pr.b(0, j0), pr.ldb, pr.transB, pr.K, N);
    if (inB >> 15)
        return 0;
    if (sizeof(T) == 4)
        return SIZE_MAX;
    const size_t depth = ((uint64_t(1) << 31) - 1) / ((inA + 1) * (inB + 1));
    return depth >= LEAST_DEPTH ? depth : 0;
}

// Whether the first elements of both operands are small, which makes it likely that all are.
template <typename T> bool startsSmall(const Problem<T> &pr) {
    if constexpr (sizeof(T) == 1)
        return false;
    else
        return (magnitudeBits(pr.A, 0, 1, std::min<size_t>(pr.transA ? pr.M : pr.K, 16)) |
                magnitudeBits(pr.B, 0, 1, std::min<size_t>(pr.transB ? pr.K : pr.N, 16))) >>
                   15 ==
               0;
}

// The low 16 bits of n elements, which do not reach further than whole vectors of dst.
template <typename T> void narrow(const T *src, size_t n, int16_t *dst) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    for (size_t j = 0; j < n; j += W) {
        const __m512i x = j + W <= n ? S::load(src + j) : S::load(src + j, S::firstLanes(n - j));
        if constexpr (sizeof(T) == 4)
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + j), _mm512_cvtepi32_epi16(x));
        else
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + j), _mm512_cvtepi64_epi16(x));
    }
}

// Packs kc x nc of op(B) into panels of up to 64 columns. Every 32-bit lane holds two
// neighbouring inner indices of a column. Rows beyond kc and columns beyond nc are zero.
template <typename T>
void packPairs(const Problem<T> &pr, size_t p0, size_t kc, size_t jc, size_t nc, int16_t *dst, Scratch &scratch) {
    const size_t pairs = divUp(kc, 2), padded = roundUp(nc, 16);
    if (pr.transB) {
        // Pairs are next to each other there. So the rest is a transposition of 32-bit lanes.
        const size_t skip = roundUp(kc, 32);
        int16_t *rows = scratch.get<int16_t>(16 * skip);
        for (size_t j = 0; j < padded; j += SHORT_NR) {
            const size_t vectors = std::min(SHORT_NV, (padded - j) / 16);
            for (size_t v = 0; v < vectors; ++v) {
                for (size_t c = 0; c < 16; ++c) {
                    const size_t column = j + v * 16 + c;
                    if (column < nc)
                        narrow(pr.b(p0, jc + column), kc, rows + c * skip);
                    if (column >= nc)
                        std::fill_n(rows + c * skip, skip, int16_t(0));
                    else if (kc % 2)
                        rows[c * skip + kc] = 0;
                }
                for (size_t q = 0; q < pairs; q += 16) {
                    __m512i r[16];
#pragma GCC unroll 16
                    for (size_t c = 0; c < 16; ++c)
                        r[c] = _mm512_load_si512(rows + c * skip + 2 * q);
                    transposeTile(r);
                    for (size_t x = 0; x < std::min<size_t>(16, pairs - q); ++x)
                        _mm512_store_si512(dst + j * 2 * pairs + ((q + x) * vectors + v) * 32, r[x]);
                }
            }
        }
        return;
    }
    // Along the rows of B, see packBlock.
    const __m512i evenLanes = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    for (size_t q = 0; q < pairs; ++q) {
        const T *even = pr.b(p0 + 2 * q, jc), *odd = 2 * q + 1 < kc ? pr.b(p0 + 2 * q + 1, jc) : nullptr;
        const T *ahead = pr.b(p0 + 2 * q + 2 * PACK_AHEAD_ROWS, jc);
        for (size_t j = 0; j < padded; j += SHORT_NR) {
            const size_t vectors = std::min(SHORT_NV, (padded - j) / 16);
            int16_t *out = dst + j * 2 * pairs + q * vectors * 32;
            for (size_t v = 0; v < vectors; ++v) {
                const size_t x = j + v * 16, cols = std::min<size_t>(16, nc - x);
                // 16 columns of a row, the lowest 32 bits of each.
                const auto load = [&](const T *row) __attribute__((always_inline, target(TARGET_ISA))) {
                    if constexpr (sizeof(T) == 4)
                        return _mm512_maskz_loadu_epi32(__mmask16(0xFFFFu >> (16 - cols)), row + x);
                    else
                        return _mm512_permutex2var_epi32(
                            _mm512_maskz_loadu_epi64(__mmask8(0xFFFFu >> (16 - cols)), row + x), evenLanes,
                            _mm512_maskz_loadu_epi64(__mmask8((0xFFFFu >> (16 - cols)) >> 8), row + x + 8));
                };
                for (size_t l = 0; l < 16 * sizeof(T); l += CACHE_LINE) {
                    _mm_prefetch(reinterpret_cast<const char *>(ahead + x) + l, _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(ahead + pr.ldb + x) + l, _MM_HINT_T0);
                }
                const __m512i low = load(even), high = odd ? load(odd) : _mm512_setzero_si512();
                _mm512_store_si512(out + v * 32, _mm512_mask_blend_epi16(ODD_WORDS, low, _mm512_slli_epi32(high, 16)));
            }
        }
    }
}

// C[MR x cols] = A * B for one panel of B, or += if add is set. Rows of A are skipA apart.
template <typename T, size_t MR, size_t NV>
[[gnu::always_inline]] inline void shortTile(size_t pairs, const int16_t *a, size_t skipA, const int16_t *b, T *c,
                                             size_t ldc, size_t cols, bool add) {
    __m512i sums[MR][NV];
#pragma GCC unroll 8
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 4
        for (size_t v = 0; v < NV; ++v)
            sums[i][v] = _mm512_setzero_si512();
    for (size_t q = 0; q < pairs; ++q, a += 2, b += NV * 32) {
        __m512i y[NV];
#pragma GCC unroll 4
        for (size_t v = 0; v < NV; ++v)
            y[v] = _mm512_load_si512(b + v * 32);
#pragma GCC unroll 8
        for (size_t i = 0; i < MR; ++i) {
            const __m512i x = _mm512_broadcastd_epi32(_mm_loadu_si32(a + i * skipA));
#pragma GCC unroll 4
            for (size_t v = 0; v < NV; ++v)
                sums[i][v] = _mm512_add_epi32(sums[i][v], _mm512_madd_epi16(x, y[v]));
        }
    }
    using S = Simd<T>;
    constexpr size_t PARTS = sizeof(T) / 4;
#pragma GCC unroll 8
    for (size_t i = 0; i < MR; ++i, c += ldc)
#pragma GCC unroll 4
        for (size_t v = 0; v < NV; ++v)
#pragma GCC unroll 2
            for (size_t part = 0; part < PARTS; ++part) {
                const size_t first = v * 16 + part * 8;
                // Only the last vector of a panel may be incomplete.
                if (v == NV - 1 && first >= cols)
                    break;
                __m512i x = sums[i][v];
                if constexpr (PARTS == 2)
                    x = _mm512_cvtepi32_epi64(part ? _mm512_extracti64x4_epi64(x, 1) : _mm512_castsi512_si256(x));
                const auto mask = S::firstLanes(std::min(S::W, cols - first));
                if (add)
                    x = S::add(x, S::load(c + first, mask));
                S::store(c + first, x, mask);
            }
}

template <typename T, size_t MR>
void shortKernel(size_t pairs, size_t nc, const int16_t *a, size_t skipA, const int16_t *packedB, T *c, size_t ldc,
                 bool add) {
    size_t j = 0;
    for (; j + SHORT_NR <= nc; j += SHORT_NR)
        shortTile<T, MR, SHORT_NV>(pairs, a, skipA, packedB + j * 2 * pairs, c + j, ldc, SHORT_NR, add);
    if (j < nc)
        withConstant<SHORT_NV>(divUp(nc - j, 16), [&]<size_t NV>(Constant<NV>) __attribute__((target(TARGET_ISA))) {
            shortTile<T, MR, NV>(pairs, a, skipA, packedB + j * 2 * pairs, c + j, ldc, nc - j, add);
        });
}

template <typename T> struct ShortKernels {
    using Fn = void (*)(size_t, size_t, const int16_t *, size_t, const int16_t *, T *, size_t, bool);
    template <size_t... I> static constexpr std::array<Fn, SHORT_MR> make(std::index_sequence<I...>) {
        return {shortKernel<T, I + 1>...};
    }
    static constexpr auto table = make(std::make_index_sequence<SHORT_MR>{});
};

struct ShortScratch {
    Scratch a, b, rows, transposed;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread. No sum may cover
// more than so many inner indices, at least 2.
template <typename T>
void shortDriver(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1, size_t mostDepth) {
    static constinit thread_local ShortScratch scratch;
    static const size_t KC = explore("GEMM_KC", 512), NC = explore("GEMM_NC", 640), MC = explore("GEMM_MC", 960);
    const size_t M = i1 - i0, N = j1 - j0;
    const size_t ncMax = roundUp(evenPart(N, NC), SHORT_NR), mcMax = evenPart(M, MC);
    // A narrow B can be deeper, see winogradTile.
    const size_t depth = std::min(divide(KC * NC, std::min(ncMax, NC)), mostDepth / 2 * 2);
    const size_t kcMax = std::min(roundUp(evenPart(pr.K, depth), 2), depth);
    const size_t skipA = roundUp(kcMax, 32) + 32;
    int16_t *packedB = scratch.b.get<int16_t>(ncMax * (kcMax + 1)), *packedA = scratch.a.get<int16_t>(mcMax * skipA);
    for (size_t ic = i0; ic < i1; ic += mcMax) {
        const size_t mc = std::min(mcMax, i1 - ic), rowPanels = divUp(mc, SHORT_MR);
        const EvenCut heights(mc, rowPanels);
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0), pairs = divUp(kc, 2);
            const T *a = pr.a(ic, p0);
            size_t lda = pr.lda;
            if (pr.transA) {
                lda = rowSkipFor<T>(kc);
                T *rows = scratch.transposed.get<T>((mc + Simd<T>::W) * lda);
                transposeInto(a, pr.lda, mc, kc, rows, lda);
                a = rows;
            }
            for (size_t i = 0; i < mc; ++i) {
                narrow(a + i * lda, kc, packedA + i * skipA);
                if (kc % 2)
                    packedA[i * skipA + kc] = 0;
            }
            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc);
                packPairs(pr, p0, kc, jc, nc, packedB, scratch.rows);
                for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                    const size_t mr = heights[r];
                    ShortKernels<T>::table[mr - 1](pairs, nc, packedA + i * skipA, skipA, packedB, pr.c(ic + i, jc),
                                                   pr.ldc, p0 != 0);
                    i += mr;
                }
            }
        }
    }
}
