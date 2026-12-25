// GEMM for small products. Included by avx512.hpp inside its namespace and target
// region.
//
// The other drivers prepare something: packed blocks of B, the terms of Winograd's
// inner product, tables of the bits of A. That is lost time if all operands fit L1,
// or if an element of B is only used for a few rows of C. This driver prepares
// nothing. It keeps tiles of C in registers and goes over the rows of B in place.
// Only a transposed B has to be copied.

// When the direct driver is faster than the others. Fitted to 5000 shapes per type,
// with 1 to 300 rows, 1 to 1500 columns and inner indices. The choice reaches 99% of
// the better way on average.
struct DirectLimits {
    // With few rows: how many, and up to how many KiB of B, which has to stay in L2.
    // It matters less for up to 6 rows.
    size_t rows, kibOfB, kibForSix;
    // With any number of rows: up to how many KiB of B and C, and to what depth.
    size_t smallB, smallC, smallK;
};
template <typename T>
constexpr DirectLimits DIRECT_LIMITS = std::is_same_v<T, float>    ? DirectLimits{32, 800, 1600, 48, 32, SIZE_MAX}
                                       : std::is_same_v<T, double> ? DirectLimits{32, 800, 1600, 48, 32, SIZE_MAX}
                                       : sizeof(T) == 1            ? DirectLimits{8, 128, 256, 2, 128, 32}
                                       : sizeof(T) == 4            ? DirectLimits{20, 800, 800, 16, 128, SIZE_MAX}
                                                                   : DirectLimits{24, 128, 256, 4, 128, SIZE_MAX};

template <typename T> bool directIsFaster(size_t M, size_t N, size_t K, bool transB) {
    constexpr DirectLimits MOST = DIRECT_LIMITS<T>;
    static const size_t DIRECT = explore("GEMM_DIRECT", 1); // 0 is never, 2 is always
    if (DIRECT != 1)
        return DIRECT;
    const size_t bytesOfB = K * N * sizeof(T), bytesOfC = M * N * sizeof(T);
    // A transposed B has to be copied, and could as well be packed.
    const size_t half = transB ? 1 : 0;
    // A large C with only a few inner indices has to be computed along its rows.
    if (M <= MOST.rows >> half && bytesOfB <= (M <= 6 ? MOST.kibForSix : MOST.kibOfB) << 10 &&
        (K >= 8 || bytesOfC <= 64 << 10))
        return true;
    return bytesOfB <= MOST.smallB << 10 >> half && bytesOfC <= MOST.smallC << 10 && K <= MOST.smallK;
}

// The same against dot products, where those are the best of the other ways, see
// few_columns.hpp. They use all lanes for a narrow C, but pack B and have to add up
// the lanes of every sum.
template <typename T> bool directBeatsDots(size_t M, size_t N, size_t K) {
    static const size_t DIRECT = explore("GEMM_DIRECT", 1);
    if (DIRECT != 1)
        return DIRECT;
    // Cycles per row of C and inner index: direct for one vector, dot for one element.
    constexpr float VECTOR = std::is_floating_point_v<T> ? 0.45f : sizeof(T) == 1 ? 1.7f : sizeof(T) == 4 ? 1.65f : 2.4f;
    constexpr float ELEMENT = std::is_floating_point_v<T> ? sizeof(T) / 128.f : sizeof(T) == 1 ? 0.02f : sizeof(T) == 4 ? 0.09f : 0.25f;
    constexpr size_t LANES = sizeof(T) == 1 ? 32 : 64 / sizeof(T);
    const float n = N, k = K, saved = VECTOR * k * float(divUp(N, LANES)) - n * (ELEMENT * k + 4);
    return K * N * sizeof(T) <= DIRECT_LIMITS<T>.kibOfB << 10 && float(M) * saved <= 250 + k * n;
}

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

constexpr size_t DIRECT_MR = 8, DIRECT_NV = 3;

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

template <typename T> struct DirectKernels {
    using Fn = void (*)(size_t, const T *, size_t, size_t, const T *, size_t, T *, size_t,
                        typename DirectSums<T>::Mask, bool);
    template <size_t NV, size_t... I> static constexpr std::array<Fn, DIRECT_MR> rows(std::index_sequence<I...>) {
        return {directTile<T, I + 1, NV>...};
    }
    template <size_t... V> static constexpr std::array<std::array<Fn, DIRECT_MR>, DIRECT_NV> all(std::index_sequence<V...>) {
        return {rows<V + 1>(std::make_index_sequence<DIRECT_MR>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<DIRECT_NV>{});
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void direct(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = DirectSums<T>;
    constexpr size_t W = S::W;
    const size_t M = i1 - i0, N = j1 - j0;
    const T *b = pr.b(0, j0);
    size_t ldb = pr.ldb;
    if (pr.transB) {
        static thread_local Scratch scratch;
        ldb = roundUp(N, CACHE_LINE / sizeof(T));
        T *rows = scratch.get<T>(pr.K * ldb);
        transposeExactly(b, pr.ldb, N, pr.K, rows, ldb);
        b = rows;
    }
    const T *a = pr.a(i0, 0);
    const size_t rowA = pr.transA ? 1 : pr.lda, stepA = pr.transA ? pr.lda : 1;
    const size_t vectors = divUp(N, W), across = divUp(vectors, DIRECT_NV), down = divUp(M, DIRECT_MR);
    const EvenCut widths(vectors, across), heights(M, down);
    // B is read once per row of tiles. So the columns of one tile are computed for
    // all rows, and only so deep that these rows of B stay in L1.
    static const size_t KC = explore("GEMM_DKC", 64), KC2 = explore("GEMM_DKC2", 100);
    const size_t kcMax = down == 1 ? pr.K : evenPart(pr.K, down == 2 ? KC2 : KC);
    for (size_t w = 0, j = 0; w < across; ++w) {
        const size_t nv = widths[w], cols = std::min(N - j, nv * W);
        const auto last = S::firstLanes(cols - (nv - 1) * W);
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            for (size_t r = 0, i = 0; r < down; ++r) {
                const size_t mr = heights[r];
                DirectKernels<T>::table[nv - 1][mr - 1](kc, a + i * rowA + p0 * stepA, rowA, stepA, b + p0 * ldb + j, ldb,
                                                        pr.c(i0 + i, j0 + j), pr.ldc, last, p0 != 0);
                i += mr;
            }
        }
        j += nv * W;
    }
}
