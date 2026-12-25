// Tiles of the float kernel that read both operands in place. Included by avx512.hpp
// inside its namespace and target region.
//
// For small products, where packing B costs more than it gains. The compiler's version
// of this loop advances five pointers per inner index, and these additions take every
// eighth slot of the two ports that the multiply-adds need.

// C[MR x NV vectors] = A * B[kc x NV vectors], or += if accumulate is set. Element (i, p)
// of A is at a[i * rowA + p * stepA], where rowA is 1 if BY_COLUMNS is set, and stepA is
// otherwise. Only the lanes of last are used in the last vector.
//
// That vector is loaded without a mask, which would take a slot of the same two ports.
// So this reads up to a vector past the end of a row, except in the last row, where this
// might be the end of B. The caller makes sure that it is not in the second to last.
//
// With FETCH, rows of B are prefetched into L1 a few steps ahead, see direct.hpp.
//
// Registers: from 0 on the sums, 24 to 27 a row of B, 28 an element of A.
template <typename T, size_t MR, size_t NV, bool BY_COLUMNS, bool FETCH>
void fpDirectTile(size_t kc, const T *a, size_t rowA, size_t stepA, const T *b, size_t ldb, T *c, size_t ldc,
                  typename Simd<T>::Mask last, bool accumulate) {
    static_assert(MR * NV <= 24 && NV <= 4);
    const size_t lda = BY_COLUMNS ? stepA : rowA;
    const size_t skip = lda * sizeof(T), left = kc - 1;
    const T *a9 = a + 9 * lda, *a18 = a + 18 * lda;
    size_t rounds = (kc - 2) / 2;
    asm volatile(R"(
        .altmacro
        .macro INSTRUCTIONS el, lanes
            .macro MULTIPLY_ADD x, y, z
                vfmadd231p\el %%zmm\x, %%zmm\y, %%zmm\z
            .endm
            .macro MULTIPLY_ADD_FROM at, base, y, z
                vfmadd231p\el \at(\base)%{1to\lanes%}, %%zmm\y, %%zmm\z
            .endm
            .macro BROADCAST at, base, z
                vbroadcasts\el \at(\base), %%zmm\z
            .endm
            # A parameter called z would also replace the one in braces.
            .macro LOAD_LAST at, base, register
                vmovup\el \at(\base), %%zmm\register%{%[last]%}%{z%}
            .endm
            .macro ADD_FROM at, z, mask
                vaddp\el \at(%[a9]), %%zmm\z, %%zmm\z\mask
            .endm
            .macro STORE_TO at, z, mask
                vmovup\el %%zmm\z, \at(%[a9])\mask
            .endm
        .endm
        .if %c[size] == 8
            INSTRUCTIONS d, 8
        .else
            INSTRUCTIONS s, 16
        .endif
        .macro LOAD_VECTOR at, base, z
            vmovups \at(\base), %%zmm\z
        .endm
        .macro CLEAR z
            vpxord %%zmm\z, %%zmm\z, %%zmm\z
        .endm
        # Calls a macro for row i of A, counted from a base pointer.
        .macro FROM_BASE what, i, at, base, more:vararg
            .if \i == 0
                \what \at, <\base>, \more
            .elseif \i == 1
                \what \at, <\base, %[skip]>, \more
            .elseif \i == 2
                \what \at, <\base, %[skip], 2>, \more
            .elseif \i == 3
                \what \at, <\base, %[skip3]>, \more
            .elseif \i == 4
                \what \at, <\base, %[skip], 4>, \more
            .elseif \i == 5
                \what \at, <\base, %[skip5]>, \more
            .elseif \i == 6
                \what \at, <\base, %[skip3], 2>, \more
            .elseif \i == 7
                \what \at, <\base, %[skip7]>, \more
            .else
                \what \at, <\base, %[skip], 8>, \more
            .endif
        .endm
        # Calls a macro for the element of A in row i at step p of a round.
        .macro FOR_ROW what, i, p, more:vararg
            .if %c[by_columns]
                .if \p
                    \what %%(\i * %c[size]), <%[a], %[skip]>, \more
                .else
                    \what %%(\i * %c[size]), <%[a]>, \more
                .endif
            .elseif \i < 9
                FROM_BASE \what, \i, %%(\p * %c[size]), <%[a]>, \more
            .elseif \i < 18
                FROM_BASE \what, %%(\i - 9), %%(\p * %c[size]), <%[a9]>, \more
            .else
                FROM_BASE \what, %%(\i - 18), %%(\p * %c[size]), <%[a18]>, \more
            .endif
        .endm
        .macro LOAD_ROW what_last, base
            .set v, 0
            .rept %c[nv] - 1
                LOAD_VECTOR %%(v * 64), <\base>, %%(24 + v)
                .set v, v + 1
            .endr
            \what_last %%(v * 64), <\base>, %%(24 + v)
        .endm
        # Row number p of a round, and one line more than it has vectors.
        .macro FETCH_ROW p
            .set v, 0
            .rept %c[nv] + 1
                .if \p
                    prefetcht0 v * 64(%[b], %[ldb5])
                .else
                    prefetcht0 v * 64(%[b], %[ldb], 4)
                .endif
                .set v, v + 1
            .endr
        .endm
        # Inner index number p of a round.
        .macro STEP p, what_last
            .if \p
                LOAD_ROW \what_last, <%[b], %[ldb]>
            .else
                LOAD_ROW \what_last, <%[b]>
            .endif
            .set i, 0
            .rept %c[mr]
                .if %c[nv] == 1
                    FOR_ROW MULTIPLY_ADD_FROM, %%(i), \p, 24, %%(i)
                .else
                    FOR_ROW BROADCAST, %%(i), \p, 28
                    .set v, 0
                    .rept %c[nv]
                        MULTIPLY_ADD 28, %%(24 + v), %%(i * %c[nv] + v)
                        .set v, v + 1
                    .endr
                .endif
                .set i, i + 1
            .endr
        .endm
        .macro ADVANCE steps
            .if %c[by_columns]
                .if \steps == 2
                    lea (%[a], %[skip], 2), %[a]
                .else
                    add %[skip], %[a]
                .endif
            .else
                add $\steps * %c[size], %[a]
                .if %c[mr] > 9
                    add $\steps * %c[size], %[a9]
                .endif
                .if %c[mr] > 18
                    add $\steps * %c[size], %[a18]
                .endif
            .endif
            .if \steps == 2
                lea (%[b], %[ldb], 2), %[b]
            .else
                add %[ldb], %[b]
            .endif
        .endm
        # Calls a macro for every sum and its place in C, masked in the last column.
        .macro FOR_SUMS what
            mov %[c], %[a9]
            .set i, 0
            .rept %c[mr]
                .set v, 0
                .rept %c[nv]
                    .if v == %c[nv] - 1
                        \what %%(v * 64), %%(i * %c[nv] + v), <%{%[last]%}>
                    .else
                        \what %%(v * 64), %%(i * %c[nv] + v), <>
                    .endif
                    .set v, v + 1
                .endr
                add %[skip_c], %[a9]
                .set i, i + 1
            .endr
        .endm

        .set i, 0
        .rept %c[mr] * %c[nv]
            CLEAR %%(i)
            .set i, i + 1
        .endr
        # The first row is on its own, because it may also be the last.
        STEP 0, LOAD_LAST
        cmpq $0, %[left]
        je 4f
        ADVANCE 1
        test %[rounds], %[rounds]
        jle 2f
        .p2align 6
    1:
        .if %c[fetch]
            FETCH_ROW 0
        .endif
        STEP 0, LOAD_VECTOR
        .if %c[fetch]
            FETCH_ROW 1
        .endif
        STEP 1, LOAD_VECTOR
        ADVANCE 2
        dec %[rounds]
        jnz 1b
    2:
        testb $1, %[left]
        jnz 3f
        STEP 0, LOAD_VECTOR
        ADVANCE 1
    3:
        STEP 0, LOAD_LAST
    4:
        testb $1, %[accumulate]
        jz 5f
        FOR_SUMS ADD_FROM
    5:
        FOR_SUMS STORE_TO
        .irp name, INSTRUCTIONS, MULTIPLY_ADD, MULTIPLY_ADD_FROM, BROADCAST, LOAD_LAST, ADD_FROM, STORE_TO, LOAD_VECTOR, CLEAR, FROM_BASE, FOR_ROW, LOAD_ROW, FETCH_ROW, STEP, ADVANCE, FOR_SUMS
            .purgem \name
        .endr
        .noaltmacro
    )"
                 : [rounds] "+r"(rounds), [a] "+r"(a), [a9] "+r"(a9), [a18] "+r"(a18), [b] "+r"(b)
                 : [skip] "r"(skip), [skip3] "r"(3 * skip), [skip5] "r"(5 * skip), [skip7] "r"(7 * skip),
                   [ldb] "r"(ldb * sizeof(T)), [ldb5] "r"(FETCH ? 5 * ldb * sizeof(T) : 0), [left] "m"(left), [c] "m"(c),
                   [skip_c] "rm"(ldc * sizeof(T)), [accumulate] "m"(accumulate), [fetch] "i"(int(FETCH)), [last] "Yk"(last),
                   [mr] "i"(MR), [nv] "i"(NV), [size] "i"(sizeof(T)), [by_columns] "i"(int(BY_COLUMNS))
                 : "memory", "cc", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9",
                   "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20",
                   "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28");
}
