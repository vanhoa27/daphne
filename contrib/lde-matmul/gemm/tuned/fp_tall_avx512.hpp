// Tall tiles of the float kernel, for a C of up to three vectors. Included by
// avx512.hpp inside its namespace and target region.
//
// The usual tile has six rows and up to four vectors. With fewer vectors, the same
// overhead per inner index is spread over fewer multiply-adds: at two vectors, one
// step has 27 micro-operations for 6 cycles of arithmetic, more than the 4 per cycle
// that the CPU can issue. At one vector there are not even enough sums to hide the
// latency. These tiles always have 24 sums.

// C[24 / NV x NV vectors] = A * B[kc x NV vectors], or += if accumulate is set. A is
// stored by rows, B is a packed panel. Only the lanes of last are used in the last
// vector of C. Fetches kc / 2 lines of ahead.
//
// Registers: from 0 on the sums, 24 to 26 a row of B, 27 an element of A.
template <typename T, size_t NV>
[[gnu::noinline]] void fpTallTile(size_t kc, const T *a, size_t lda, const T *b, T *c, size_t ldc,
                                  typename Simd<T>::Mask last, bool accumulate, Lines ahead) {
    static_assert(NV <= 3);
    const T *a9 = a + 9 * lda, *a18 = a + 18 * lda;
    size_t rounds = kc / 2, line;
    const size_t skip = lda * sizeof(T), skipC = ldc * sizeof(T);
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
        .macro LOAD_VECTOR at, z
            vmovups \at(%[b]), %%zmm\z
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
        .macro FOR_ROW what, i, at, more:vararg
            .if \i < 9
                FROM_BASE \what, \i, \at, <%[a]>, \more
            .elseif \i < 18
                FROM_BASE \what, %%(\i - 9), \at, <%[a9]>, \more
            .else
                FROM_BASE \what, %%(\i - 18), \at, <%[a18]>, \more
            .endif
        .endm
        # Inner index number p of a round.
        .macro STEP p
            .set v, 0
            .rept %c[nv]
                LOAD_VECTOR %%((\p * %c[nv] + v) * 64), %%(24 + v)
                .set v, v + 1
            .endr
            .set i, 0
            .rept 24 / %c[nv]
                .if %c[nv] == 1
                    FOR_ROW MULTIPLY_ADD_FROM, %%(i), %%(\p * %c[size]), 24, %%(i)
                .else
                    FOR_ROW BROADCAST, %%(i), %%(\p * %c[size]), 27
                    .set v, 0
                    .rept %c[nv]
                        MULTIPLY_ADD 27, %%(24 + v), %%(i * %c[nv] + v)
                        .set v, v + 1
                    .endr
                .endif
                .set i, i + 1
            .endr
        .endm
        # Calls a macro for every sum and its place in C, masked in the last column.
        .macro FOR_SUMS what
            mov %[c], %[a9]
            .set i, 0
            .rept 24 / %c[nv]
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
        .rept 24
            CLEAR %%(i)
            .set i, i + 1
        .endr
        test %[rounds], %[rounds]
        jz 2f
        .p2align 6
    1:
        mov (%[ahead]), %[line]
        prefetcht1 (%[base], %[line])
        STEP 0
        STEP 1
        add $2 * %c[size], %[a]
        add $2 * %c[size], %[a9]
        add $2 * %c[size], %[a18]
        add $2 * %c[nv] * 64, %[b]
        add $8, %[ahead]
        dec %[rounds]
        jnz 1b
    2:
        testb $1, %[kc]
        jz 3f
        STEP 0
    3:
        testb $1, %[accumulate]
        jz 4f
        FOR_SUMS ADD_FROM
    4:
        FOR_SUMS STORE_TO
        .irp name, INSTRUCTIONS, MULTIPLY_ADD, MULTIPLY_ADD_FROM, BROADCAST, ADD_FROM, STORE_TO, LOAD_VECTOR, CLEAR, FROM_BASE, FOR_ROW, STEP, FOR_SUMS
            .purgem \name
        .endr
        .noaltmacro
    )"
                 : [rounds] "+r"(rounds), [a] "+r"(a), [a9] "+r"(a9), [a18] "+r"(a18), [b] "+r"(b),
                   [ahead] "+r"(ahead.offsets), [line] "=&r"(line)
                 : [skip] "r"(skip), [skip3] "r"(3 * skip), [skip5] "r"(5 * skip), [skip7] "r"(7 * skip),
                   [base] "r"(ahead.base), [kc] "m"(kc), [c] "m"(c), [skip_c] "m"(skipC), [accumulate] "m"(accumulate),
                   [last] "Yk"(last), [nv] "i"(NV), [size] "i"(sizeof(T))
                 : "memory", "cc", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9",
                   "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20",
                   "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27");
}
