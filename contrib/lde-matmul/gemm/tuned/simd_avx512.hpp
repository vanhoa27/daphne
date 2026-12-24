// AVX-512 vector types for the shared kernel sources. Included by avx512.hpp
// inside its namespace and target region, never on its own.

template <typename ElementT> struct Simd;

template <> struct Simd<float> {
    using T = float;
    using V = __m512;
    using Mask = __mmask16;
    static constexpr size_t W = 16;

    // Lanes 0..n-1, for 1 <= n <= W.
    static Mask firstLanes(size_t n) { return Mask(0xFFFFu >> (W - n)); }
    static V zero() { return _mm512_setzero_ps(); }
    static V load(const T *p) { return _mm512_loadu_ps(p); }
    static V load(const T *p, Mask m) { return _mm512_maskz_loadu_ps(m, p); }
    static V broadcast(const T *p) { return _mm512_set1_ps(*p); }
    static void store(T *p, V v) { _mm512_storeu_ps(p, v); }
    static void stream(T *p, V v) { _mm512_stream_ps(p, v); }
    static void store(T *p, V v, Mask m) { _mm512_mask_storeu_ps(p, m, v); }
    static V add(V a, V b) { return _mm512_add_ps(a, b); }
    static V fma(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
};

template <> struct Simd<double> {
    using T = double;
    using V = __m512d;
    using Mask = __mmask8;
    static constexpr size_t W = 8;

    static Mask firstLanes(size_t n) { return Mask(0xFFu >> (W - n)); }
    static V zero() { return _mm512_setzero_pd(); }
    static V load(const T *p) { return _mm512_loadu_pd(p); }
    static V load(const T *p, Mask m) { return _mm512_maskz_loadu_pd(m, p); }
    static V broadcast(const T *p) { return _mm512_set1_pd(*p); }
    static void store(T *p, V v) { _mm512_storeu_pd(p, v); }
    static void stream(T *p, V v) { _mm512_stream_pd(p, v); }
    static void store(T *p, V v, Mask m) { _mm512_mask_storeu_pd(p, m, v); }
    static V add(V a, V b) { return _mm512_add_pd(a, b); }
    static V fma(V a, V b, V c) { return _mm512_fmadd_pd(a, b, c); }
};

// Integers modulo 2^32 and 2^64: signed and unsigned are the same thing here.
template <> struct Simd<uint32_t> {
    using T = uint32_t;
    using V = __m512i;
    using Mask = __mmask16;
    static constexpr size_t W = 16;

    static Mask firstLanes(size_t n) { return Mask(0xFFFFu >> (W - n)); }
    static V zero() { return _mm512_setzero_si512(); }
    static V load(const T *p) { return _mm512_loadu_si512(p); }
    static V load(const T *p, Mask m) { return _mm512_maskz_loadu_epi32(m, p); }
    static V broadcast(const T *p) { return _mm512_set1_epi32(static_cast<int>(*p)); }
    static void store(T *p, V v) { _mm512_storeu_si512(p, v); }
    static void store(T *p, V v, Mask m) { _mm512_mask_storeu_epi32(p, m, v); }
    static V add(V a, V b) { return _mm512_add_epi32(a, b); }
    static V sub(V a, V b) { return _mm512_sub_epi32(a, b); }
    static V mul(V a, V b) { return _mm512_mullo_epi32(a, b); }
};

template <> struct Simd<uint64_t> {
    using T = uint64_t;
    using V = __m512i;
    using Mask = __mmask8;
    static constexpr size_t W = 8;

    static Mask firstLanes(size_t n) { return Mask(0xFFu >> (W - n)); }
    static V zero() { return _mm512_setzero_si512(); }
    static V load(const T *p) { return _mm512_loadu_si512(p); }
    static V load(const T *p, Mask m) { return _mm512_maskz_loadu_epi64(m, p); }
    static V broadcast(const T *p) { return _mm512_set1_epi64(static_cast<long long>(*p)); }
    static void store(T *p, V v) { _mm512_storeu_si512(p, v); }
    static void store(T *p, V v, Mask m) { _mm512_mask_storeu_epi64(p, m, v); }
    static V add(V a, V b) { return _mm512_add_epi64(a, b); }
    static V sub(V a, V b) { return _mm512_sub_epi64(a, b); }
    static V mul(V a, V b) { return _mm512_mullo_epi64(a, b); }
};

// Same number of lanes as Simd<T>, but untyped, for code that only moves
// elements.
template <size_t BYTES> struct Lanes;

template <> struct Lanes<4> {
    using V = __m512i;
    static V zero() { return _mm512_setzero_si512(); }
    static V load(const void *p, __mmask16 m) { return _mm512_maskz_loadu_epi32(m, p); }
    static void store(void *p, V v) { _mm512_storeu_si512(p, v); }
    static void store(void *p, V v, __mmask16 m) { _mm512_mask_storeu_epi32(p, m, v); }
};

template <> struct Lanes<8> {
    using V = __m512i;
    static V zero() { return _mm512_setzero_si512(); }
    static V load(const void *p, __mmask8 m) { return _mm512_maskz_loadu_epi64(m, p); }
    static void store(void *p, V v) { _mm512_storeu_si512(p, v); }
    static void store(void *p, V v, __mmask8 m) { _mm512_mask_storeu_epi64(p, m, v); }
};

inline void prefetchWrite(const void *p) { _m_prefetchw(const_cast<void *>(p)); }

// Transposes a full tile in registers. In: rows of 4-byte elements. Out: columns.
inline void transposeTile(__m512i (&r)[16]) {
    __m512i t[16];
#pragma GCC unroll 8
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 16; i += 4) {
        r[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
        r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
        r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        t[i] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0x88);
        t[i + 4] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0xDD);
        t[i + 8] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0x88);
        t[i + 12] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0xDD);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        r[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        r[i + 4] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0x88);
        r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xDD);
        r[i + 12] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0xDD);
    }
}

// The same for 8-byte elements.
inline void transposeTile(__m512i (&r)[8]) {
    __m512i t[8];
#pragma GCC unroll 4
    for (int i = 0; i < 8; i += 2) {
        t[i] = _mm512_unpacklo_epi64(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi64(r[i], r[i + 1]);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) {
        r[i] = _mm512_shuffle_i64x2(t[i], t[i + 2], 0x88);
        r[i + 2] = _mm512_shuffle_i64x2(t[i], t[i + 2], 0xDD);
        r[i + 4] = _mm512_shuffle_i64x2(t[i + 4], t[i + 6], 0x88);
        r[i + 6] = _mm512_shuffle_i64x2(t[i + 4], t[i + 6], 0xDD);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) {
        t[i] = _mm512_shuffle_i64x2(r[i], r[i + 4], 0x88);
        t[i + 2] = _mm512_shuffle_i64x2(r[i + 2], r[i + 6], 0x88);
        t[i + 4] = _mm512_shuffle_i64x2(r[i], r[i + 4], 0xDD);
        t[i + 6] = _mm512_shuffle_i64x2(r[i + 2], r[i + 6], 0xDD);
    }
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i)
        r[i] = t[i];
}
