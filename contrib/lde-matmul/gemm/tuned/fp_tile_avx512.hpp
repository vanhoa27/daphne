// The tile of the float kernel in assembly. Included by avx512.hpp inside its
// namespace and target region.
//
// The compiler's version of this loop reuses the register of a broadcast element
// for a sum and then has to copy sums around, on the ports that the multiply-adds
// need. Without these copies, it also pays to prefetch packed B from L2 into L1.

constexpr size_t FP_AHEAD_BYTES = 1024;

// C[MR x NV vectors] = A[MR x kc] * B[kc x NV vectors], or += if accumulate is
// set. A is stored by rows, B is a packed panel. Only the lanes of last are used
// in the last vector of C. Fetches kc / 2 lines of ahead.
//
// Registers: from 0 on the sums, 24 to 27 a row of B, 28 an element of A.
template <typename T, size_t MR, size_t NV, bool BY_COLUMNS, int ORDER = 0>
[[gnu::always_inline]] inline void fpTile(size_t kc, const T *a, size_t lda, const T *b, T *c, size_t ldc,
                                          typename Simd<T>::Mask last, bool accumulate, Lines ahead) {
    static_assert(MR <= 6 && NV <= 4);
    const T *a3 = a + (BY_COLUMNS ? 1 : 3) * lda;
    T *c3 = c + 3 * ldc;
    ptrdiff_t line;
    size_t rounds = kc / 2;
    asm volatile(R"(
        .altmacro
        .macro INSTRUCTIONS el
            .macro MULTIPLY_ADD x, y, z
                vfmadd231p\el %%zmm\x, %%zmm\y, %%zmm\z
            .endm
            .macro BROADCAST at, base, z
                vbroadcasts\el \at(\base), %%zmm\z
            .endm
            .macro ADD_FROM at, base, z, mask
                vaddp\el \at(\base), %%zmm\z, %%zmm\z\mask
            .endm
            .macro STORE_TO at, base, z, mask
                vmovup\el %%zmm\z, \at(\base)\mask
            .endm
        .endm
        .if %c[size] == 8
            INSTRUCTIONS d
        .else
            INSTRUCTIONS s
        .endif
        .macro LOAD_VECTOR at, base, z
            vmovups \at(\base), %%zmm\z
        .endm
        .macro CLEAR z
            vpxord %%zmm\z, %%zmm\z, %%zmm\z
        .endm
        # Calls a macro for row i of a matrix with two pointers, three rows apart.
        .macro FOR_ROW what, i, at, first, third, skip, more:vararg
            .if \i == 0
                \what \at, <\first>, \more
            .elseif \i == 1
                \what \at, <\first, \skip>, \more
            .elseif \i == 2
                \what \at, <\first, \skip, 2>, \more
            .elseif \i == 3
                \what \at, <\third>, \more
            .elseif \i == 4
                \what \at, <\third, \skip>, \more
            .else
                \what \at, <\third, \skip, 2>, \more
            .endif
        .endm
        # Inner index number p of a round.
        .macro STEP p
            .set v, 0
            .rept %c[nv]
                prefetcht0 %c[distance] + (\p * %c[nv] + v) * 64(%[b])
                LOAD_VECTOR %%((\p * %c[nv] + v) * 64), <%[b]>, %%(24 + v)
                .set v, v + 1
            .endr
            .if %c[by_columns]
                .if \p == 0
                    prefetcht0 %c[size] * (%c[mr] - 1)(%[a], %[lda], 8)
                .else
                    prefetcht0 %c[size] * (%c[mr] - 1)(%[a3], %[lda], 8)
                .endif
            .endif
            .set i, 0
            .rept %c[mr]
                .if %c[by_columns] == 0
                    FOR_ROW BROADCAST, %%(i), %%(\p * %c[size]), <%[a]>, <%[a3]>, <%[lda]>, 28
                .elseif \p == 0
                    BROADCAST %%(i * %c[size]), <%[a]>, 28
                .else
                    BROADCAST %%(i * %c[size]), <%[a3]>, 28
                .endif
                .set v, 0
                .rept %c[nv]
                    MULTIPLY_ADD 28, %%(24 + v), %%(i * %c[nv] + v)
                    .set v, v + 1
                .endr
                .set i, i + 1
            .endr
        .endm
        # Calls a macro for every sum and its place in C, masked in the last column.
        .macro FOR_SUMS what
            .set i, 0
            .rept %c[mr]
                .set q, 0
                .rept %c[nv]
                    .if %c[order] == 1
                        .set v, %c[nv] - 1 - q
                    .else
                        .set v, q
                    .endif
                    .if v == %c[nv] - 1
                        FOR_ROW \what, %%(i), %%(v * 64), <%[c]>, <%[c3]>, <%[ldc]>, %%(i * %c[nv] + v), <%{%[last]%}>
                    .else
                        FOR_ROW \what, %%(i), %%(v * 64), <%[c]>, <%[c3]>, <%[ldc]>, %%(i * %c[nv] + v), <>
                    .endif
                    .set q, q + 1
                .endr
                .set i, i + 1
            .endr
        .endm

        .set i, 0
        .rept %c[mr] * %c[nv]
            CLEAR %%(i)
            .set i, i + 1
        .endr
        test %[rounds], %[rounds]
        jz 2f

        # Two steps per round, because loop overhead competes with the
        # multiply-adds for ports.
        .p2align 6
    1:
        mov (%[ahead]), %[line]
        prefetcht1 (%[base], %[line])
        STEP 0
        STEP 1
        .if %c[by_columns]
            lea (%[a], %[lda], 2), %[a]
            lea (%[a3], %[lda], 2), %[a3]
        .else
            add $2 * %c[size], %[a]
            add $2 * %c[size], %[a3]
        .endif
        add $2 * %c[nv] * 64, %[b]
        add $8, %[ahead]
        dec %[rounds]
        jnz 1b
    2:
        testb $1, %b[kc]
        jz 3f
        STEP 0
    3:
        testb %[accumulate], %[accumulate]
        jz 4f
        FOR_SUMS ADD_FROM
    4:
        FOR_SUMS STORE_TO
        .irp name, INSTRUCTIONS, MULTIPLY_ADD, BROADCAST, ADD_FROM, STORE_TO, LOAD_VECTOR, CLEAR, FOR_ROW, STEP, FOR_SUMS
            .purgem \name
        .endr
        .noaltmacro
    )"
                 : [rounds] "+r"(rounds), [a] "+r"(a), [a3] "+r"(a3), [b] "+r"(b), [ahead] "+r"(ahead.offsets),
                   [line] "=&r"(line)
                 : [kc] "r"(kc), [base] "r"(ahead.base), [lda] "r"(lda * sizeof(T)), [c] "r"(c), [c3] "r"(c3), [ldc] "r"(ldc * sizeof(T)),
                   [accumulate] "r"(accumulate), [last] "Yk"(last), [mr] "i"(MR), [nv] "i"(NV), [size] "i"(sizeof(T)),
                   [by_columns] "i"(int(BY_COLUMNS)), [order] "i"(ORDER),
                   [distance] "i"(FP_AHEAD_BYTES)
                 : "memory", "cc", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9",
                   "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20",
                   "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28");
}
