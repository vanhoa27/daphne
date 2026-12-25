// 8-bit integer GEMM for CPUs without AVX-512: the kernel this directory started
// from. It only has to be correct; the compiler vectorises it well enough.
// Included by avx2.hpp inside its namespace.

inline void int8Kernel4x4(size_t kc, const uint8_t *a, const uint8_t *b, uint8_t *c, size_t ldc, size_t mr, size_t nr,
                          bool add) {
    uint8_t acc[4][4] = {};
    for (size_t p = 0; p < kc; ++p)
#pragma GCC unroll 4
        for (size_t j = 0; j < 4; ++j)
#pragma GCC unroll 4
            for (size_t i = 0; i < 4; ++i)
                acc[i][j] = static_cast<uint8_t>(acc[i][j] + a[4 * p + i] * b[4 * p + j]);
    for (size_t i = 0; i < mr; ++i)
        for (size_t j = 0; j < nr; ++j)
            c[i * ldc + j] = static_cast<uint8_t>((add ? c[i * ldc + j] : 0) + acc[i][j]);
}

// Computes columns [j0, j1) of C on the calling thread, for its own rows. Does not share any.
inline void int8Tile(const Problem<uint8_t> &pr, RowShare &share, size_t j0, size_t j1) {
    constexpr size_t MC = 160, NC = 800, KC = 512;
    const size_t i0 = share.firstRow(), i1 = share.lastRow();
    share.keep();
    static constinit thread_local Scratch scratchA, scratchB;
    uint8_t *packedA = scratchA.get<uint8_t>(MC * KC), *packedB = scratchB.get<uint8_t>(NC * KC);
    for (size_t jc = j0; jc < j1; jc += NC) {
        const size_t nc = std::min(NC, j1 - jc);
        for (size_t p0 = 0; p0 < pr.K; p0 += KC) {
            const size_t kc = std::min(KC, pr.K - p0);
            for (size_t j = 0; j < nc; j += 4)
                for (size_t p = 0; p < kc; ++p)
                    for (size_t x = 0; x < 4; ++x)
                        packedB[j * kc + 4 * p + x] = j + x < nc ? *pr.b(p0 + p, jc + j + x) : 0;
            for (size_t ic = i0; ic < i1; ic += MC) {
                const size_t mc = std::min(MC, i1 - ic);
                for (size_t i = 0; i < mc; i += 4)
                    for (size_t p = 0; p < kc; ++p)
                        for (size_t x = 0; x < 4; ++x)
                            packedA[i * kc + 4 * p + x] = i + x < mc ? *pr.a(ic + i + x, p0 + p) : 0;
                for (size_t j = 0; j < nc; j += 4)
                    for (size_t i = 0; i < mc; i += 4)
                        int8Kernel4x4(kc, packedA + i * kc, packedB + j * kc, pr.c(ic + i, jc + j), pr.ldc,
                                      std::min<size_t>(4, mc - i), std::min<size_t>(4, nc - j), p0 != 0);
            }
        }
    }
    pr.deliver(i0, i1, j0, j1);
}
