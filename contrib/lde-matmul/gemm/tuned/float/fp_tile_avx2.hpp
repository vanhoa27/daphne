// The tile of the float kernel for the AVX2 path. Included by avx2.hpp inside its
// namespace and target region. The AVX-512 one is in assembly.

// One inner index: acc += A[:, p] * B[p, :].
template <typename T, size_t MR, size_t NV>
[[gnu::always_inline]] inline void fpStep(const T *a, size_t rowStep, const T *b, typename Simd<T>::V (&acc)[MR][NV]) {
    using S = Simd<T>;
    typename S::V row[NV];
#pragma GCC unroll 8
    for (size_t v = 0; v < NV; ++v)
        row[v] = S::load(b + v * S::W);
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i) {
        const auto x = S::broadcast(a + i * rowStep);
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::fma(x, row[v], acc[i][v]);
    }
}

// C[MR x NV vectors] = A[MR x kc] * B[kc x NV vectors], or += if accumulate is
// set. A is stored by rows or columns, B is a packed panel. Fetches kc / 2 lines
// of ahead.
template <typename T, size_t MR, size_t NV, bool BY_COLUMNS>
[[gnu::always_inline]] inline void fpTile(size_t kc, const T *a, size_t lda, const T *b, T *c, size_t ldc,
                                          typename Simd<T>::Mask last, bool accumulate, Lines ahead) {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr size_t W = S::W;
    const size_t rowStep = BY_COLUMNS ? 1 : lda, columnStep = BY_COLUMNS ? lda : 1;

    V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::zero();

    // Two steps per round, because loop overhead competes with the multiply-adds
    // for ports. More steps gain nothing.
    for (; kc >= 2; kc -= 2, a += 2 * columnStep, b += 2 * NV * W, ++ahead.offsets) {
        fetchLine(ahead.base + *ahead.offsets);
        fpStep(a, rowStep, b, acc);
        fpStep(a + columnStep, rowStep, b + NV * W, acc);
    }
    if (kc)
        fpStep(a, rowStep, b, acc);

#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i, c += ldc) {
#pragma GCC unroll 8
        for (size_t v = 0; v + 1 < NV; ++v)
            S::store(c + v * W, accumulate ? S::add(acc[i][v], S::load(c + v * W)) : acc[i][v]);
        T *end = c + (NV - 1) * W;
        S::store(end, accumulate ? S::add(acc[i][NV - 1], S::load(end, last)) : acc[i][NV - 1], last);
    }
}
