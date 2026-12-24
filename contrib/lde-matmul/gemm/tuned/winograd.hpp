// Integer GEMM modulo 2^32 and 2^64. Included once per instruction set, inside
// its namespace and target region.
//
// 32-bit multiplication is two uops and 64-bit three, while an addition is one,
// and all compete for the same ports. So the kernels use Winograd's inner
// product (1968), which trades every second multiplication for an addition:
//
//   a0 b0 + a1 b1 = (a0 + b1) (a1 + b0) - a0 a1 - b0 b1
//
// The last two terms belong to one row of A or one column of B and are summed
// up once per block. All of it is exact modulo 2^n. It would not be for floats.

// C[MR x NR] = A[MR x kc] * B[kc x NR], or += if add is set. A is read in place,
// B is a packed panel. An odd last index is paired with zeros: B holds them, A
// may end right there.
template <typename T, size_t MR, size_t NV>
void winogradKernel(size_t kc, const T *a, size_t lda, const T *b, const T *rowTerms, const T *columnTerms, T *c,
                    size_t ldc, typename Simd<T>::Mask last, bool add) {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr size_t W = S::W;

    V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::zero();

    for (; kc >= 2; kc -= 2, a += 2, b += 2 * NV * W) {
        V even[NV], odd[NV];
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v) {
            even[v] = S::load(b + v * W);
            odd[v] = S::load(b + (NV + v) * W);
        }
#pragma GCC unroll 32
        for (size_t i = 0; i < MR; ++i) {
            const V x = S::broadcast(a + i * lda), y = S::broadcast(a + i * lda + 1);
#pragma GCC unroll 8
            for (size_t v = 0; v < NV; ++v)
                acc[i][v] = S::add(acc[i][v], S::mul(S::add(odd[v], x), S::add(even[v], y)));
        }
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

template <typename T> struct WinogradKernels {
    using S = Simd<T>;
    using Fn = void (*)(size_t, const T *, size_t, const T *, const T *, const T *, T *, size_t, typename S::Mask, bool);
    static constexpr size_t MR = INT_MR, NV = INT_NV, NR = NV * S::W;

    template <size_t V, size_t... I> static constexpr std::array<Fn, MR> byRows(std::index_sequence<I...>) {
        return {winogradKernel<T, I + 1, V>...};
    }
    template <size_t... V> static constexpr std::array<std::array<Fn, MR>, NV> all(std::index_sequence<V...>) {
        return {byRows<V + 1>(std::make_index_sequence<MR>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<NV>{});
};

// The terms of one row of A: sum over q of a[2q] * a[2q + 1].
template <typename T> T rowTerm(const T *a, size_t kc) {
    T sum = 0;
#pragma omp simd reduction(+ : sum)
    for (size_t q = 0; q < kc / 2; ++q)
        sum += a[2 * q] * a[2 * q + 1];
    return sum;
}

// The terms of all columns of one packed panel.
template <typename T> void panelTerms(const T *b, size_t kc, size_t vectors, T *terms) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    for (size_t v = 0; v < vectors; ++v) {
        auto sum = S::zero();
        const T *x = b + v * W;
        for (size_t q = 0; q < kc / 2; ++q, x += 2 * vectors * W)
            sum = S::add(sum, S::mul(S::load(x), S::load(x + vectors * W)));
        S::store(terms + v * W, sum);
    }
}

// Copies rows x cols of a matrix stored the other way round.
template <typename T>
void transposeInto(const T *src, size_t stride, size_t rows, size_t cols, T *dst, size_t dstStride) {
    constexpr size_t W = Simd<T>::W;
    for (size_t i = 0; i < rows; i += W) {
        const size_t height = std::min(W, rows - i);
        for (size_t j = 0; j < cols; j += W) {
            const size_t width = std::min(W, cols - j);
            const auto mask = Simd<T>::firstLanes(height);
            typename Lanes<sizeof(T)>::V r[W];
            for (size_t x = 0; x < W; ++x)
                r[x] = x < width ? Lanes<sizeof(T)>::load(src + (j + x) * stride + i, mask) : Lanes<sizeof(T)>::zero();
            transposeTile(r);
            for (size_t x = 0; x < height; ++x)
                Lanes<sizeof(T)>::store(dst + (i + x) * dstStride + j, r[x]);
        }
    }
}

struct WinogradScratch {
    Scratch a, b, terms;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void winogradTile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = Simd<T>;
    using Kernels = WinogradKernels<T>;
    constexpr size_t W = S::W, MR = Kernels::MR, NR = Kernels::NR;
    static thread_local WinogradScratch scratch;
    static const Blocking blocking{explore("GEMM_KC", INT_BLOCKING<T>.kc), explore("GEMM_NC", INT_BLOCKING<T>.nc)};
    static const size_t MC = explore("GEMM_MC", 1000);

    const size_t mcMax = divUp(i1 - i0, divUp(i1 - i0, MC));
    const size_t kcMax = roundUp(divUp(pr.K, divUp(pr.K, blocking.kc)), 2);
    const size_t ncMax = roundUp(divUp(j1 - j0, divUp(j1 - j0, blocking.nc)), NR);
    T *packedB = scratch.b.template get<T>((kcMax + W) * (ncMax + NR));
    T *columnTerms = scratch.terms.template get<T>(ncMax + NR + mcMax), *rowTerms = columnTerms + ncMax + NR;

    for (size_t ic = i0; ic < i1; ic += mcMax) {
        const size_t mc = std::min(mcMax, i1 - ic), rowPanels = divUp(mc, MR);
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            const T *a = pr.a(ic, p0);
            size_t lda = pr.lda;
            if (pr.transA) {
                lda = roundUp(kcMax, W) + W;
                T *rows = scratch.a.template get<T>((mcMax + W) * lda);
                transposeInto(a, pr.lda, mc, kc, rows, lda);
                a = rows;
            }
            for (size_t i = 0; i < mc; ++i)
                rowTerms[i] = rowTerm(a + i * lda, kc);

            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc);
                for (size_t j = 0; j < nc; j += NR) {
                    const size_t cols = std::min(NR, nc - j), vectors = divUp(cols, W);
                    T *panel = packedB + j * kc;
                    for (size_t v = 0; v < vectors; ++v)
                        packColumns(pr, p0, kc, jc + j + v * W, std::min(W, cols - v * W), panel + v * W, vectors * W);
                    panelTerms(panel, kc, vectors, columnTerms + j);
                }
                for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                    const size_t mr = (mc - i) / (rowPanels - r);
                    for (size_t j = 0; j < nc; j += NR) {
                        const size_t cols = std::min(NR, nc - j), vectors = divUp(cols, W);
                        Kernels::table[vectors - 1][mr - 1](kc, a + i * lda, lda, packedB + j * kc, rowTerms + i,
                                                            columnTerms + j, pr.c(ic + i, jc + j), pr.ldc,
                                                            S::firstLanes(cols - (vectors - 1) * W), p0 != 0);
                    }
                    i += mr;
                }
            }
        }
    }
}
