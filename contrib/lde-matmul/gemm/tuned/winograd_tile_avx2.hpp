// The tile of the Winograd kernel for the AVX2 path. Included by avx2.hpp inside its
// namespace and target region. The AVX-512 one is in assembly.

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

// C[MR x NR] = A[MR x kc] * B[kc x NR], or += if add is set. A is read in place,
// B is a packed panel. An odd last index is paired with zeros: B holds them, A
// may end right there. Fetches a line of ahead per inner index.
template <typename T, size_t MR, size_t NV>
[[gnu::always_inline]] inline void intTile(size_t kc, const T *a, size_t lda, const T *b, const T *rowTerms,
                                           const T *columnTerms, T *c, size_t ldc, typename Simd<T>::Mask last, bool add,
                                           const char *const *ahead) {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr size_t W = S::W;

    V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::zero();

    for (; kc >= 2; kc -= 2, a += 2, b += 2 * NV * W, ahead += 2) {
        fetchLine(ahead[0]);
        fetchLine(ahead[1]);
        V even[NV], odd[NV];
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v) {
            even[v] = S::load(b + v * W);
            odd[v] = S::load(b + (NV + v) * W);
        }
#pragma GCC unroll 32
        for (size_t i = 0; i < MR; ++i)
            winogradRow(a + i * lda, acc[i], even, odd);
    }
    if (kc) {
#pragma GCC unroll 32
        for (size_t i = 0; i < MR; ++i) {
            const V x = S::broadcast(a + i * lda);
#pragma GCC unroll 8
            for (size_t v = 0; v < NV; ++v)
                acc[i][v] = S::add(acc[i][v], S::mul(x, S::load(b + v * W)));
        }
    }

#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i, c += ldc) {
        const V row = S::broadcast(rowTerms + i);
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v) {
            V r = S::sub(S::sub(acc[i][v], row), S::load(columnTerms + v * W));
            if (v + 1 < NV) {
                if (add)
                    r = S::add(r, S::load(c + v * W));
                S::store(c + v * W, r);
            } else {
                if (add)
                    r = S::add(r, S::load(c + v * W, last));
                S::store(c + v * W, r, last);
            }
        }
    }
}

// The terms of one row of A: sum over q of a[2q] * a[2q + 1].
template <typename T> T rowTerm(const T *a, size_t kc) {
    T sum = 0;
    for (size_t q = 0; q < kc / 2; ++q)
        sum += a[2 * q] * a[2 * q + 1];
    return sum;
}
