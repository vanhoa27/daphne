// One row of the Winograd kernel in assembly. Included by avx512.hpp inside its
// namespace and target region.
//
// The compiler reorders integer vector arithmetic freely and then needs more
// than the 32 registers. This order keeps both ports for 512-bit arithmetic busy
// (12.7 of 12.8 products per cycle for 32 bits): broadcast each pair of A once,
// then sum, multiply and accumulate one vector of C after the other.

#define WINOGRAD_STEP(EL, V, X, Y, S, T)                                                                               \
    "vpadd" EL " %[" X "], %[odd" V "], %[" S "]\n\t"                                                                  \
    "vpadd" EL " %[" Y "], %[even" V "], %[" T "]\n\t"                                                                 \
    "vpmull" EL " %[" T "], %[" S "], %[" S "]\n\t"                                                                    \
    "vpadd" EL " %[" S "], %[acc" V "], %[acc" V "]\n\t"

#define WINOGRAD_ROW(EL, STEPS, ACCS, TEMPS, ROWS)                                                                     \
    asm("vpbroadcast" EL " %[a0], %[x]\n\t"                                                                            \
        "vpbroadcast" EL " %[a1], %[y]\n\t" STEPS                                                                      \
        : ACCS, [x] "=&v"(x), [y] "=&v"(y)TEMPS                                                                        \
        : [a0] "m"(a[0]), [a1] "m"(a[1]), ROWS)

#define WINOGRAD_ACC(V) [acc##V] "+v"(acc[V])
#define WINOGRAD_B(V) [even##V] "v"(even[V]), [odd##V] "v"(odd[V])
#define WINOGRAD_COMMA ,

// acc[v] += (odd[v] + a[0]) * (even[v] + a[1]) for NV vectors.
#define DEFINE_WINOGRAD_ROW(T, EL)                                                                                     \
    template <size_t NV>                                                                                               \
    [[gnu::always_inline]] inline void winogradRow(const T *a, __m512i (&acc)[NV], const __m512i(&even)[NV],           \
                                                   const __m512i(&odd)[NV]) {                                          \
        __m512i x, y, s, t;                                                                                            \
        if constexpr (NV == 1)                                                                                         \
            WINOGRAD_ROW(EL, WINOGRAD_STEP(EL, "0", "x", "y", "x", "y"), WINOGRAD_ACC(0), , WINOGRAD_B(0));            \
        else if constexpr (NV == 2)                                                                                    \
            WINOGRAD_ROW(EL,                                                                                           \
                         WINOGRAD_STEP(EL, "0", "x", "y", "s", "t") WINOGRAD_STEP(EL, "1", "x", "y", "x", "y"),        \
                         WINOGRAD_ACC(0) WINOGRAD_COMMA WINOGRAD_ACC(1),                                               \
                         WINOGRAD_COMMA[s] "=&v"(s) WINOGRAD_COMMA[t] "=&v"(t),                                        \
                         WINOGRAD_B(0) WINOGRAD_COMMA WINOGRAD_B(1));                                                  \
        else if constexpr (NV == 3)                                                                                    \
            WINOGRAD_ROW(EL,                                                                                           \
                         WINOGRAD_STEP(EL, "0", "x", "y", "s", "t") WINOGRAD_STEP(EL, "1", "x", "y", "s", "t")         \
                             WINOGRAD_STEP(EL, "2", "x", "y", "x", "y"),                                               \
                         WINOGRAD_ACC(0) WINOGRAD_COMMA WINOGRAD_ACC(1) WINOGRAD_COMMA WINOGRAD_ACC(2),                \
                         WINOGRAD_COMMA[s] "=&v"(s) WINOGRAD_COMMA[t] "=&v"(t),                                        \
                         WINOGRAD_B(0) WINOGRAD_COMMA WINOGRAD_B(1) WINOGRAD_COMMA WINOGRAD_B(2));                     \
        else                                                                                                           \
            WINOGRAD_ROW(                                                                                              \
                EL,                                                                                                    \
                WINOGRAD_STEP(EL, "0", "x", "y", "s", "t") WINOGRAD_STEP(EL, "1", "x", "y", "s", "t")                  \
                    WINOGRAD_STEP(EL, "2", "x", "y", "s", "t") WINOGRAD_STEP(EL, "3", "x", "y", "x", "y"),             \
                WINOGRAD_ACC(0) WINOGRAD_COMMA WINOGRAD_ACC(1) WINOGRAD_COMMA WINOGRAD_ACC(2) WINOGRAD_COMMA           \
                    WINOGRAD_ACC(3),                                                                                   \
                WINOGRAD_COMMA[s] "=&v"(s) WINOGRAD_COMMA[t] "=&v"(t),                                                 \
                WINOGRAD_B(0) WINOGRAD_COMMA WINOGRAD_B(1) WINOGRAD_COMMA WINOGRAD_B(2) WINOGRAD_COMMA WINOGRAD_B(3)); \
    }

DEFINE_WINOGRAD_ROW(uint32_t, "d")
DEFINE_WINOGRAD_ROW(uint64_t, "q")

// The terms of one row of A: sum over q of a[2q] * a[2q + 1]. An odd last element
// has no partner.
inline uint32_t rowTerm(const uint32_t *a, size_t kc) {
    // The upper half of a 64-bit lane times the lower one: one uop, where a
    // 32-bit multiplication is two.
    __m512i sum = _mm512_setzero_si512();
    const auto step = [&sum](__m512i x) __attribute__((target("avx512f"))) {
        sum = _mm512_add_epi64(sum, _mm512_mul_epu32(x, _mm512_srli_epi64(x, 32)));
    };
    for (kc &= ~size_t(1); kc >= 16; kc -= 16, a += 16)
        step(_mm512_loadu_si512(a));
    if (kc)
        step(_mm512_maskz_loadu_epi32(__mmask16(0xFFFFu >> (16 - kc)), a));
    return static_cast<uint32_t>(_mm512_reduce_add_epi64(sum));
}

inline uint64_t rowTerm(const uint64_t *a, size_t kc) {
    __m512i sum = _mm512_setzero_si512();
    const auto step = [&sum](__m512i x, __m512i y) __attribute__((target("avx512f,avx512dq"))) {
        sum = _mm512_add_epi64(sum, _mm512_mullo_epi64(_mm512_unpacklo_epi64(x, y), _mm512_unpackhi_epi64(x, y)));
    };
    for (kc &= ~size_t(1); kc >= 16; kc -= 16, a += 16)
        step(_mm512_loadu_si512(a), _mm512_loadu_si512(a + 8));
    if (kc) {
        const __mmask16 mask = __mmask16(0xFFFFu >> (16 - kc));
        step(_mm512_maskz_loadu_epi64(__mmask8(mask), a),
             kc > 8 ? _mm512_maskz_loadu_epi64(__mmask8(mask >> 8), a + 8) : _mm512_setzero_si512());
    }
    return static_cast<uint64_t>(_mm512_reduce_add_epi64(sum));
}

#undef WINOGRAD_STEP
#undef WINOGRAD_ROW
#undef WINOGRAD_ACC
#undef WINOGRAD_B
#undef WINOGRAD_COMMA
#undef DEFINE_WINOGRAD_ROW
