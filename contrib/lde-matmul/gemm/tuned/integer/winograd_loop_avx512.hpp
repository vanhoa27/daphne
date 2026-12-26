// The inner loop of the Winograd kernel in assembly. Included by avx512.hpp inside
// its namespace and target region.
//
// It is one group of instructions per vector of C, for two inner indices at once:
//
//   p = x + odd;  t = y + even;  p *= t;  acc += p
//
// with x and y broadcast from A, even and odd from two rows of B. All arithmetic
// goes to ports 0 and 5. A 64-bit multiplication is three uops with 15 cycles of
// latency there, and the scheduler sees only about ten groups ahead. Written
// naively, a load, the additions and the multiplication are a chain of 25 cycles,
// as long as that window: then port 0 often finds nothing to do and the loop
// falls into a pattern of 4.7 instead of 5.3 products per cycle (in 9 of 10 cases,
// for milliseconds at a time). So the chain is cut at both ends:
//
// - A is broadcast one row before its use, B reloaded right after its last one.
// - The last addition comes one group late, when its product is nearly done.
//
// That gives 5.2. It matters less for 32 bits, where the multiplication is two
// uops with 10 cycles: 12.4 -> 12.5 of 12.8.

// sums[MR x NV vectors] = Winograd products of 4 * rounds inner indices without
// the terms of the rows and columns. Fetches 4 * rounds lines of ahead.
//
// With WIDE, A and B change roles, see wide.hpp: b is a packed panel of A^T, and a
// points to MR neighbouring columns of B, whose rows are lda apart. The sums are
// added to those in memory, which are sumSkip apart. FETCH prefetches further along
// the rows of B then, from ahead on, and the next rows into L1. All at once would be
// cheaper to write, but 10% slower.
//
// Registers: from 0 on the sums, up to 23 the odd and then the even rows of B, 24
// to 27 x and y of two rows in turns, 28 t, 29 and 30 p of two groups in turns.
// Everything alternates with period 2, so two pairs of inner indices make a round
// for any MR and NV.
template <size_t MR, size_t NV, bool WIDE = false, bool FETCH = true, typename T>
[[gnu::always_inline]] inline void winogradLoop(size_t rounds, const T *a, size_t lda, const T *b, T *sums,
                                                const void *ahead, size_t sumSkip = 0) {
    static_assert(MR * NV + 2 * NV <= 24);
    // Three rows further, or for WIDE, the distance of three rows in bytes.
    const T *a3 = WIDE ? reinterpret_cast<const T *>(3 * lda * sizeof(T)) : a + 3 * lda, *nextA, *nextB;
    const char *line;
    asm volatile(R"(
        .altmacro
        .macro INSTRUCTIONS el
            .macro PLUS x, y, z
                vpadd\el %%zmm\x, %%zmm\y, %%zmm\z
            .endm
            .macro TIMES x, y, z
                vpmull\el %%zmm\x, %%zmm\y, %%zmm\z
            .endm
            .macro BROADCAST at, base, z
                vpbroadcast\el \at(\base), %%zmm\z
            .endm
            .macro PLUS_FROM at, z
                vpadd\el \at(%[sums]), %%zmm\z, %%zmm\z
            .endm
        .endm
        .if %c[size] == 8
            INSTRUCTIONS q
        .else
            INSTRUCTIONS d
        .endif

        # The pair of A for row g of the round. Row 2 MR is the first of the next.
        .macro LOAD_A_FROM g, at, base
            BROADCAST %%(\at), <\base>, %%(24 + 2 * ((\g) & 1))
            BROADCAST %%(\at + %c[size]), <\base>, %%(25 + 2 * ((\g) & 1))
        .endm
        .macro LOAD_A_FROM_ROWS g, at, first, second
            BROADCAST %%(\at), <\first>, %%(24 + 2 * ((\g) & 1))
            BROADCAST %%(\at), <\second>, %%(25 + 2 * ((\g) & 1))
        .endm
        .macro LOAD_A g
            .set row, (\g) %% %c[mr]
            .set at, (\g) / %c[mr] * 2 * %c[size]
            .if %c[wide]
                .if (\g) == 2 * %c[mr]
                    LOAD_A_FROM_ROWS \g, 0, <%[nextA]>, <%[nextA], %[lda]>
                .elseif at == 0
                    LOAD_A_FROM_ROWS \g, %%(row * %c[size]), <%[a]>, <%[a], %[lda]>
                .else
                    LOAD_A_FROM_ROWS \g, %%(row * %c[size]), <%[a], %[lda], 2>, <%[a], %[a3]>
                .endif
            .elseif (\g) == 2 * %c[mr]
                LOAD_A_FROM \g, 0, <%[nextA]>
            .elseif row == 0
                LOAD_A_FROM \g, %%(at), <%[a]>
            .elseif row == 1
                LOAD_A_FROM \g, %%(at), <%[a], %[lda]>
            .elseif row == 2
                LOAD_A_FROM \g, %%(at), <%[a], %[lda], 2>
            .elseif row == 3
                LOAD_A_FROM \g, %%(at), <%[a3]>
            .elseif row == 4
                LOAD_A_FROM \g, %%(at), <%[a3], %[lda]>
            .else
                LOAD_A_FROM \g, %%(at), <%[a3], %[lda], 2>
            .endif
        .endm
        # Prefetch number i < 4 of a round.
        .macro FETCH_NEXT i
            .if !%c[wide]
                mov \i * 8(%[ahead]), %[line]
                prefetcht1 (%[line])
            .elseif \i == 0
                prefetcht1 (%[ahead])
                prefetcht0 (%[nextA])
            .elseif \i == 1
                prefetcht1 (%[ahead], %[lda])
                prefetcht0 (%[nextA], %[lda])
            .elseif \i == 2
                prefetcht1 (%[ahead], %[lda], 2)
                prefetcht0 (%[nextA], %[lda], 2)
            .else
                prefetcht1 (%[ahead], %[a3])
                prefetcht0 (%[nextA], %[a3])
            .endif
        .endm
        # Vector v of an even and an odd row of B.
        .macro LOAD_VECTOR at, base, z
            vmovdqu64 \at(\base), %%zmm\z
        .endm
        .macro LOAD_B v, first, base
            LOAD_VECTOR %%((\first + \v) * 64), <\base>, %%(24 - %c[nv] + \v)
            LOAD_VECTOR %%((\first + %c[nv] + \v) * 64), <\base>, %%(24 - 2 * %c[nv] + \v)
        .endm
        # Adds product number k to its sum, where k may be -1.
        .macro ACCUMULATE k
            .set sum, (\k + %c[mr] * %c[nv]) %% (%c[mr] * %c[nv])
            PLUS %%(29 + ((\k) & 1)), %%(sum), %%(sum)
        .endm
        .macro CLEAR z
            vpxord %%zmm\z, %%zmm\z, %%zmm\z
        .endm
        .macro STORE z
            vmovdqa64 %%zmm\z, \z * 64(%[sums])
        .endm
        .macro ADD_TO_MEMORY at, z
            PLUS_FROM \at, %%(\z)
            vmovdqa64 %%zmm\z, \at(%[sums])
        .endm

        .set i, 0
        .rept %c[mr] * %c[nv]
            CLEAR %%(i)
            .set i, i + 1
        .endr
        CLEAR 30
        .set v, 0
        .rept %c[nv]
            LOAD_B %%(v), 0, <%[b]>
            .set v, v + 1
        .endr
        LOAD_A 0

        .p2align 6
    1:
        # In the last round, what is loaded for the next one must not lie outside
        # the matrix. So load something else.
        .if %c[wide]
            lea (%[a], %[lda], 4), %[nextA]
        .else
            lea 4 * %c[size](%[a]), %[nextA]
        .endif
        lea 4 * %c[nv] * 64(%[b]), %[nextB]
        cmp $1, %[rounds]
        cmove %[a], %[nextA]
        cmove %[b], %[nextB]
        .set g, 0
        .rept 2 * %c[mr]
            .set i, 0
            .rept 4
                .if i * 2 * %c[mr] / 4 == g && %c[fetch]
                    FETCH_NEXT %%(i)
                .endif
                .set i, i + 1
            .endr
            LOAD_A %%(g + 1)
            .set v, 0
            .rept %c[nv]
                .set k, g * %c[nv] + v
                PLUS %%(24 + 2 * (g & 1)), %%(24 - 2 * %c[nv] + v), %%(29 + (k & 1))
                PLUS %%(25 + 2 * (g & 1)), %%(24 - %c[nv] + v), 28
                .if g == %c[mr] - 1
                    LOAD_B %%(v), %%(2 * %c[nv]), <%[b]>
                .elseif g == 2 * %c[mr] - 1
                    LOAD_B %%(v), 0, <%[nextB]>
                .endif
                TIMES 28, %%(29 + (k & 1)), %%(29 + (k & 1))
                ACCUMULATE %%(k - 1)
                .set v, v + 1
            .endr
            .set g, g + 1
        .endr
        mov %[nextA], %[a]
        mov %[nextB], %[b]
        .if !%c[wide]
            add $4 * %c[size], %[a3]
            add $32, %[ahead]
        .elseif %c[fetch]
            lea (%[ahead], %[lda], 4), %[ahead]
        .endif
        dec %[rounds]
        jnz 1b

        ACCUMULATE %%(2 * %c[mr] * %c[nv] - 1)
        .if %c[wide]
            .set i, 0
            .rept %c[mr]
                .set v, 0
                .rept %c[nv]
                    ADD_TO_MEMORY %%(v * 64), %%(i * %c[nv] + v)
                    .set v, v + 1
                .endr
                add %[sumSkip], %[sums]
                .set i, i + 1
            .endr
        .else
            .set i, 0
            .rept %c[mr] * %c[nv]
                STORE %%(i)
                .set i, i + 1
            .endr
        .endif
        .irp name, INSTRUCTIONS, PLUS, TIMES, BROADCAST, PLUS_FROM, LOAD_A_FROM, LOAD_A_FROM_ROWS, LOAD_A, FETCH_NEXT, LOAD_VECTOR, LOAD_B, ACCUMULATE, CLEAR, STORE, ADD_TO_MEMORY
            .purgem \name
        .endr
        .noaltmacro
    )"
                 : [rounds] "+r"(rounds), [a] "+r"(a), [a3] "+r"(a3), [b] "+r"(b), [ahead] "+r"(ahead),
                   [sums] "+r"(sums), [nextA] "=&r"(nextA), [nextB] "=&r"(nextB), [line] "=&r"(line)
                 : [lda] "r"(lda * sizeof(T)), [sumSkip] "r"(sumSkip * sizeof(T)), [mr] "i"(MR), [nv] "i"(NV),
                   [size] "i"(sizeof(T)), [wide] "i"(WIDE), [fetch] "i"(FETCH)
                 : "memory", "cc", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9",
                   "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20",
                   "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30");
}

// Starts the sums of a tile with as many inner indices as whole rounds cover, and
// returns their number.
template <size_t MR, size_t NV, typename T>
[[gnu::always_inline]] inline size_t winogradRounds(size_t kc, const T *a, size_t lda, const T *b,
                                                    __m512i (&acc)[MR][NV], const char *const *ahead) {
    constexpr size_t W = 64 / sizeof(T);
    alignas(64) T sums[MR * NV * W];
    if (kc >= 4)
        winogradLoop<MR, NV>(kc / 4, a, lda, b, sums, ahead);
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = kc >= 4 ? _mm512_load_si512(sums + (i * NV + v) * W) : _mm512_setzero_si512();
    return kc / 4 * 4;
}

// acc[v] += (odd[v] + a[0]) * (even[v] + a[1]) for NV vectors: what is left after
// the last round.
template <typename T, size_t NV>
[[gnu::always_inline]] inline void winogradRow(const T *a, __m512i (&acc)[NV], const __m512i (&even)[NV],
                                               const __m512i (&odd)[NV]) {
    using S = Simd<T>;
    const __m512i x = S::broadcast(a), y = S::broadcast(a + 1);
#pragma GCC unroll 8
    for (size_t v = 0; v < NV; ++v)
        acc[v] = S::add(acc[v], S::mul(S::add(odd[v], x), S::add(even[v], y)));
}

// The sum of all lanes modulo 2^64. The intrinsic for this adds signed numbers, which must not
// overflow.
inline uint64_t sumOfLanes(__m512i v) {
    const __m256i four = _mm256_add_epi64(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    const __m128i two = _mm_add_epi64(_mm256_castsi256_si128(four), _mm256_extracti128_si256(four, 1));
    return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_add_epi64(two, _mm_unpackhi_epi64(two, two))));
}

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
    return static_cast<uint32_t>(sumOfLanes(sum));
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
    return sumOfLanes(sum);
}
