// AVX2 vector types for the shared kernel sources. Included by avx2.hpp inside
// its namespace, never on its own.

template <typename ElementT> struct Simd;

// maskload and maskstore take one sign bit per lane.
alignas(64) inline constexpr int32_t LANES32[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(64) inline constexpr int64_t LANES64[8] = {-1, -1, -1, -1, 0, 0, 0, 0};

inline __m256i firstLanes32(size_t n) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(LANES32 + 8 - n));
}
inline __m256i firstLanes64(size_t n) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(LANES64 + 4 - n));
}

template <> struct Simd<float> {
    using T = float;
    using V = __m256;
    using Mask = __m256i;
    static constexpr size_t W = 8;

    // Lanes 0..n-1, for 1 <= n <= W.
    static Mask firstLanes(size_t n) { return firstLanes32(n); }
    static V zero() { return _mm256_setzero_ps(); }
    static V load(const T *p) { return _mm256_loadu_ps(p); }
    static V load(const T *p, Mask m) { return _mm256_maskload_ps(p, m); }
    static V broadcast(const T *p) { return _mm256_broadcast_ss(p); }
    static void store(T *p, V v) { _mm256_storeu_ps(p, v); }
    static void store(T *p, V v, Mask m) { _mm256_maskstore_ps(p, m, v); }
    static V add(V a, V b) { return _mm256_add_ps(a, b); }
    static V fma(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
};

template <> struct Simd<double> {
    using T = double;
    using V = __m256d;
    using Mask = __m256i;
    static constexpr size_t W = 4;

    static Mask firstLanes(size_t n) { return firstLanes64(n); }
    static V zero() { return _mm256_setzero_pd(); }
    static V load(const T *p) { return _mm256_loadu_pd(p); }
    static V load(const T *p, Mask m) { return _mm256_maskload_pd(p, m); }
    static V broadcast(const T *p) { return _mm256_broadcast_sd(p); }
    static void store(T *p, V v) { _mm256_storeu_pd(p, v); }
    static void store(T *p, V v, Mask m) { _mm256_maskstore_pd(p, m, v); }
    static V add(V a, V b) { return _mm256_add_pd(a, b); }
    static V fma(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
};

// Integers modulo 2^32 and 2^64: signed and unsigned are the same thing here.
template <> struct Simd<uint32_t> {
    using T = uint32_t;
    using V = __m256i;
    using Mask = __m256i;
    static constexpr size_t W = 8;

    static Mask firstLanes(size_t n) { return firstLanes32(n); }
    static V zero() { return _mm256_setzero_si256(); }
    static V load(const T *p) { return _mm256_loadu_si256(reinterpret_cast<const V *>(p)); }
    static V load(const T *p, Mask m) { return _mm256_maskload_epi32(reinterpret_cast<const int *>(p), m); }
    static V broadcast(const T *p) { return _mm256_set1_epi32(static_cast<int>(*p)); }
    static void store(T *p, V v) { _mm256_storeu_si256(reinterpret_cast<V *>(p), v); }
    static void store(T *p, V v, Mask m) { _mm256_maskstore_epi32(reinterpret_cast<int *>(p), m, v); }
    static V add(V a, V b) { return _mm256_add_epi32(a, b); }
    static V sub(V a, V b) { return _mm256_sub_epi32(a, b); }
    static V mul(V a, V b) { return _mm256_mullo_epi32(a, b); }
};

template <> struct Simd<uint64_t> {
    using T = uint64_t;
    using V = __m256i;
    using Mask = __m256i;
    static constexpr size_t W = 4;

    static Mask firstLanes(size_t n) { return firstLanes64(n); }
    static V zero() { return _mm256_setzero_si256(); }
    static V load(const T *p) { return _mm256_loadu_si256(reinterpret_cast<const V *>(p)); }
    static V load(const T *p, Mask m) { return _mm256_maskload_epi64(reinterpret_cast<const long long *>(p), m); }
    static V broadcast(const T *p) { return _mm256_set1_epi64x(static_cast<long long>(*p)); }
    static void store(T *p, V v) { _mm256_storeu_si256(reinterpret_cast<V *>(p), v); }
    static void store(T *p, V v, Mask m) { _mm256_maskstore_epi64(reinterpret_cast<long long *>(p), m, v); }
    static V add(V a, V b) { return _mm256_add_epi64(a, b); }
    static V sub(V a, V b) { return _mm256_sub_epi64(a, b); }
    // AVX2 has no 64-bit multiplication: low halves in full, plus both cross
    // products, of which only the low half reaches the result.
    static V mul(V a, V b) {
        const V cross = _mm256_mullo_epi32(a, _mm256_shuffle_epi32(b, 0xB1));
        const V high = _mm256_add_epi32(cross, _mm256_slli_epi64(cross, 32));
        return _mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_and_si256(high, _mm256_set1_epi64x(-1ll << 32)));
    }
};

template <size_t BYTES> struct Lanes;

template <> struct Lanes<4> {
    using V = __m256i;
    static V zero() { return _mm256_setzero_si256(); }
    static V load(const void *p, __m256i m) { return _mm256_maskload_epi32(static_cast<const int *>(p), m); }
    static void store(void *p, V v) { _mm256_storeu_si256(static_cast<__m256i *>(p), v); }
    static void store(void *p, V v, __m256i m) { _mm256_maskstore_epi32(static_cast<int *>(p), m, v); }
};

template <> struct Lanes<8> {
    using V = __m256i;
    static V zero() { return _mm256_setzero_si256(); }
    static V load(const void *p, __m256i m) { return _mm256_maskload_epi64(static_cast<const long long *>(p), m); }
    static void store(void *p, V v) { _mm256_storeu_si256(static_cast<__m256i *>(p), v); }
    static void store(void *p, V v, __m256i m) { _mm256_maskstore_epi64(static_cast<long long *>(p), m, v); }
};

// No PREFETCHW: not every CPU with AVX2 has it.
inline void prefetchWrite(const void *p) { _mm_prefetch(static_cast<const char *>(p), _MM_HINT_T0); }

// Transposes a full tile in registers. In: rows of 4-byte elements. Out: columns.
inline void transposeTile(__m256i (&r)[8]) {
    __m256i t[8];
#pragma GCC unroll 4
    for (int i = 0; i < 8; i += 2) {
        t[i] = _mm256_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm256_unpackhi_epi32(r[i], r[i + 1]);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 8; i += 4) {
        r[i] = _mm256_unpacklo_epi64(t[i], t[i + 2]);
        r[i + 1] = _mm256_unpackhi_epi64(t[i], t[i + 2]);
        r[i + 2] = _mm256_unpacklo_epi64(t[i + 1], t[i + 3]);
        r[i + 3] = _mm256_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        t[i] = _mm256_permute2x128_si256(r[i], r[i + 4], 0x20);
        t[i + 4] = _mm256_permute2x128_si256(r[i], r[i + 4], 0x31);
    }
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i)
        r[i] = t[i];
}

// The same for 8-byte elements.
inline void transposeTile(__m256i (&r)[4]) {
    const __m256i t0 = _mm256_unpacklo_epi64(r[0], r[1]), t1 = _mm256_unpackhi_epi64(r[0], r[1]);
    const __m256i t2 = _mm256_unpacklo_epi64(r[2], r[3]), t3 = _mm256_unpackhi_epi64(r[2], r[3]);
    r[0] = _mm256_permute2x128_si256(t0, t2, 0x20);
    r[1] = _mm256_permute2x128_si256(t1, t3, 0x20);
    r[2] = _mm256_permute2x128_si256(t0, t2, 0x31);
    r[3] = _mm256_permute2x128_si256(t1, t3, 0x31);
}

// The AVX-512 version starts a tile with an assembly loop. This one leaves all
// inner indices to the common code.
template <size_t MR, size_t NV, typename T>
[[gnu::always_inline]] inline size_t winogradRounds(size_t, const T *, size_t, const T *, __m256i (&acc)[MR][NV],
                                                    const char *const *) {
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = _mm256_setzero_si256();
    return 0;
}

// acc[v] += (odd[v] + a[0]) * (even[v] + a[1]) for NV vectors.
template <typename T, size_t NV>
[[gnu::always_inline]] inline void winogradRow(const T *a, __m256i (&acc)[NV], const __m256i (&even)[NV],
                                               const __m256i (&odd)[NV]) {
    using S = Simd<T>;
    const __m256i x = S::broadcast(a), y = S::broadcast(a + 1);
#pragma GCC unroll 8
    for (size_t v = 0; v < NV; ++v)
        acc[v] = S::add(acc[v], S::mul(S::add(odd[v], x), S::add(even[v], y)));
}

// The terms of one row of A: sum over q of a[2q] * a[2q + 1].
template <typename T> T rowTerm(const T *a, size_t kc) {
    T sum = 0;
    for (size_t q = 0; q < kc / 2; ++q)
        sum += a[2 * q] * a[2 * q + 1];
    return sum;
}
