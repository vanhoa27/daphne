// The tile of the Winograd kernel in assembly. Included by avx512.hpp inside its
// namespace and target region.
//
// The loop has one group of instructions per vector of C, for two inner indices at
// once:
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

// What the end of a tile needs, in the order in which the assembly reads it.
template <typename T> struct TileEnd {
    T *c;
    size_t skipBytes;
    const T *rowTerms, *columnTerms;
    size_t add;
};

// C[MR x NV vectors] = A[MR x kc] * B[kc x NV vectors], or += if add is set. A is
// read in place, B is a packed panel. An odd last index is paired with zeros: B
// holds them, A may end right there. Only the lanes of last are used in the last
// vector of C. Fetches a line of ahead per inner index, up to a multiple of 4.
//
// Registers: from 0 on the sums, up to 23 the odd and then the even rows of B, 24
// to 27 x and y of two rows in turns, 28 t, 29 and 30 p of two groups in turns.
// Everything alternates with period 2, so two pairs of inner indices make a round
// for any MR and NV.
template <typename T, size_t MR, size_t NV>
[[gnu::always_inline]] inline void intTile(size_t kc, const T *a, size_t lda, const T *b, const T *rowTerms,
                                           const T *columnTerms, T *c, size_t ldc, typename Simd<T>::Mask last, bool add,
                                           const char *const *ahead) {
    static_assert(MR * NV + 2 * NV <= 24);
    const TileEnd<T> end{c, ldc * sizeof(T), rowTerms, columnTerms, add};
    const T *a3 = a + 3 * lda, *nextA, *nextB;
    const char *line;
    size_t rounds = kc / 4;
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
            .macro PLUS_FROM at, base, z, mask
                vpadd\el \at(\base), %%zmm\z, %%zmm\z\mask
            .endm
            .macro MINUS_FROM at, base, z
                vpsub\el \at(\base), %%zmm\z, %%zmm\z
            .endm
            .macro MINUS x, z
                vpsub\el %%zmm\x, %%zmm\z, %%zmm\z
            .endm
        .endm
        .if %c[size] == 8
            INSTRUCTIONS q
        .else
            INSTRUCTIONS d
        .endif
        # vmovdqu64 cannot mask lanes of 32 bits.
        .macro STORE_TO at, base, z, mask
            .if %c[size] == 8
                vmovdqu64 %%zmm\z, \at(\base)\mask
            .else
                vmovdqu32 %%zmm\z, \at(\base)\mask
            .endif
        .endm
        .macro LOAD_VECTOR at, base, z
            vmovdqu64 \at(\base), %%zmm\z
        .endm
        .macro CLEAR z
            vpxord %%zmm\z, %%zmm\z, %%zmm\z
        .endm

        # The pair of A for row g of the round. Row 2 MR is the first of the next.
        .macro LOAD_A_FROM g, at, base
            BROADCAST %%(\at), <\base>, %%(24 + 2 * ((\g) & 1))
            BROADCAST %%(\at + %c[size]), <\base>, %%(25 + 2 * ((\g) & 1))
        .endm
        .macro LOAD_A g
            .set row, (\g) %% %c[mr]
            .set at, (\g) / %c[mr] * 2 * %c[size]
            .if (\g) == 2 * %c[mr]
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
        # Vector v of an even and an odd row of B.
        .macro LOAD_B v, first, base
            LOAD_VECTOR %%((\first + \v) * 64), <\base>, %%(24 - %c[nv] + \v)
            LOAD_VECTOR %%((\first + %c[nv] + \v) * 64), <\base>, %%(24 - 2 * %c[nv] + \v)
        .endm
        # Adds product number k to its sum, where k may be -1.
        .macro ACCUMULATE k
            .set sum, (\k + %c[mr] * %c[nv]) %% (%c[mr] * %c[nv])
            PLUS %%(29 + ((\k) & 1)), %%(sum), %%(sum)
        .endm

        .set i, 0
        .rept %c[mr] * %c[nv]
            CLEAR %%(i)
            .set i, i + 1
        .endr
        test %[rounds], %[rounds]
        jz 2f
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
        lea 4 * %c[size](%[a]), %[nextA]
        lea 4 * %c[nv] * 64(%[b]), %[nextB]
        cmp $1, %[rounds]
        cmove %[a], %[nextA]
        cmove %[b], %[nextB]
        .set g, 0
        .rept 2 * %c[mr]
            .set i, 0
            .rept 4
                .if i * 2 * %c[mr] / 4 == g
                    mov i * 8(%[ahead]), %[line]
                    prefetcht1 (%[line])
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
        add $4 * %c[size], %[a]
        add $4 * %c[size], %[a3]
        add $4 * %c[nv] * 64, %[b]
        add $32, %[ahead]
        dec %[rounds]
        jnz 1b
        ACCUMULATE %%(2 * %c[mr] * %c[nv] - 1)
    2:

        # Another pair of inner indices.
        testb $2, %b[kc]
        jz 3f
        .set v, 0
        .rept %c[nv]
            LOAD_B %%(v), 0, <%[b]>
            .set v, v + 1
        .endr
        .set g, 0
        .rept %c[mr]
            LOAD_A %%(g)
            .set v, 0
            .rept %c[nv]
                PLUS %%(24 + 2 * (g & 1)), %%(24 - 2 * %c[nv] + v), 29
                PLUS %%(25 + 2 * (g & 1)), %%(24 - %c[nv] + v), 28
                TIMES 28, 29, 29
                PLUS 29, %%(g * %c[nv] + v), %%(g * %c[nv] + v)
                .set v, v + 1
            .endr
            .set g, g + 1
        .endr
        add $2 * %c[size], %[a]
        add $2 * %c[size], %[a3]
        add $2 * %c[nv] * 64, %[b]
    3:
        # A single one: x and y are a and 0, and the odd row of B is 0 as well.
        testb $1, %b[kc]
        jz 4f
        .set v, 0
        .rept %c[nv]
            LOAD_VECTOR %%(v * 64), <%[b]>, %%(24 - %c[nv] + v)
            .set v, v + 1
        .endr
        .purgem LOAD_A_FROM
        .macro LOAD_A_FROM g, at, base
            BROADCAST \at, <\base>, 24
        .endm
        .set g, 0
        .rept %c[mr]
            LOAD_A %%(g)
            .set v, 0
            .rept %c[nv]
                TIMES 24, %%(24 - %c[nv] + v), 29
                PLUS 29, %%(g * %c[nv] + v), %%(g * %c[nv] + v)
                .set v, v + 1
            .endr
            .set g, g + 1
        .endr
    4:

        # Subtracts the terms, adds C and stores the sums there.
        mov 0(%[end]), %[a]
        mov 8(%[end]), %[b]
        mov 16(%[end]), %[ahead]
        mov 24(%[end]), %[line]
        .set i, 0
        .rept %c[mr]
            BROADCAST %%(i * %c[size]), <%[ahead]>, 28
            .set v, 0
            .rept %c[nv]
                MINUS 28, %%(i * %c[nv] + v)
                MINUS_FROM %%(v * 64), <%[line]>, %%(i * %c[nv] + v)
                .set v, v + 1
            .endr
            .set i, i + 1
        .endr
        # Calls a macro for every sum and its place in C, masked in the last column.
        .macro FOR_SUMS what
            mov %[a], %[a3]
            .set i, 0
            .rept %c[mr]
                .set v, 0
                .rept %c[nv]
                    .if v == %c[nv] - 1
                        \what %%(v * 64), <%[a3]>, %%(i * %c[nv] + v), <%{%[last]%}>
                    .else
                        \what %%(v * 64), <%[a3]>, %%(i * %c[nv] + v), <>
                    .endif
                    .set v, v + 1
                .endr
                .if i < %c[mr] - 1
                    add %[b], %[a3]
                .endif
                .set i, i + 1
            .endr
        .endm
        cmpq $0, 32(%[end])
        je 5f
        FOR_SUMS PLUS_FROM
    5:
        FOR_SUMS STORE_TO
        .irp name, INSTRUCTIONS, PLUS, TIMES, BROADCAST, PLUS_FROM, MINUS_FROM, MINUS, STORE_TO, LOAD_VECTOR, CLEAR, LOAD_A_FROM, LOAD_A, LOAD_B, ACCUMULATE, FOR_SUMS
            .purgem \name
        .endr
        .noaltmacro
    )"
                 : [rounds] "+r"(rounds), [a] "+r"(a), [a3] "+r"(a3), [b] "+r"(b), [ahead] "+r"(ahead),
                   [nextA] "=&r"(nextA), [nextB] "=&r"(nextB), [line] "=&r"(line)
                 : [kc] "r"(kc), [lda] "r"(lda * sizeof(T)), [end] "r"(&end), [last] "Yk"(last), [mr] "i"(MR),
                   [nv] "i"(NV), [size] "i"(sizeof(T))
                 : "memory", "cc", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9",
                   "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20",
                   "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30");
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
