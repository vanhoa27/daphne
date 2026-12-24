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

// A row of tiles, as wide as the block of B. rowTerms are those of its rows of A,
// columnTerms those of the whole block.
template <typename T, size_t MR>
void intKernel(size_t kc, size_t nc, const T *a, size_t lda, const T *packedB, const T *rowTerms, const T *columnTerms,
               T *c, size_t ldc, bool add, LineQueue &ahead) {
    using S = Simd<T>;
    constexpr size_t W = S::W, NR = INT_NV * W;
    size_t j = 0;
    for (; j + NR <= nc; j += NR)
        intTile<T, MR, INT_NV>(kc, a, lda, packedB + j * kc, rowTerms, columnTerms + j, c + j, ldc, S::firstLanes(W),
                               add, ahead.take(kc));
    if (j == nc)
        return;
    const size_t vectors = divUp(nc - j, W);
    const auto last = S::firstLanes(nc - j - (vectors - 1) * W);
    withConstant<INT_NV>(vectors, [&]<size_t NV>(Constant<NV>) __attribute__((target(TARGET_ISA))) {
        intTile<T, MR, NV>(kc, a, lda, packedB + j * kc, rowTerms, columnTerms + j, c + j, ldc, last, add,
                           ahead.take(kc));
    });
}

template <typename T> struct IntKernels {
    using Fn = void (*)(size_t, size_t, const T *, size_t, const T *, const T *, const T *, T *, size_t, bool,
                        LineQueue &);
    template <size_t... I> static constexpr std::array<Fn, INT_MR> make(std::index_sequence<I...>) {
        return {intKernel<T, I + 1>...};
    }
    static constexpr auto table = make(std::make_index_sequence<INT_MR>{});
};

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

struct WinogradScratch {
    Scratch a, b, terms;
    LineQueue ahead;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void intDriver(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    constexpr size_t W = Simd<T>::W, MR = INT_MR, NR = INT_NV * W;
    static thread_local WinogradScratch scratch;
    static const Blocking blocking{explore("GEMM_KC", INT_BLOCKING<T>.kc), explore("GEMM_NC", INT_BLOCKING<T>.nc)};
    static const size_t MC = explore("GEMM_MC", 1000), AHEAD = explore("GEMM_AHEAD", 3);
    static const size_t FEW = explore("GEMM_FEW", 192), KCF = explore("GEMM_KCF", 128), NCF = explore("GEMM_NCF", 512);

    // With few rows, loading B takes a large part of the time. Then the next
    // block moves into L2 during the current one, and both have to fit.
    const bool few = i1 - i0 <= FEW;
    const size_t NC = few ? NCF : blocking.nc, ncMax = roundUp(divUp(j1 - j0, divUp(j1 - j0, NC)), NR);
    // A narrow B leaves room in L2 for a deeper block, and then every tile of C is
    // loaded and stored less often.
    const size_t KC = (few ? KCF * NCF : blocking.kc * blocking.nc) / std::min(ncMax, NC);
    const size_t mcMax = divUp(i1 - i0, divUp(i1 - i0, MC));
    const size_t kcMax = roundUp(divUp(pr.K, divUp(pr.K, KC)), 2);
    T *packedB = scratch.b.template get<T>((kcMax + W) * (ncMax + NR));
    T *columnTerms = scratch.terms.template get<T>(ncMax + NR + mcMax), *rowTerms = columnTerms + ncMax + NR;
    LineQueue &ahead = scratch.ahead;
    ahead.begin(pr.bytes(i1 - i0, j1 - j0), packedB, kcMax);

    for (size_t ic = i0; ic < i1; ic += mcMax) {
        const size_t mc = std::min(mcMax, i1 - ic), rowPanels = divUp(mc, MR);
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            const T *a = pr.a(ic, p0);
            size_t lda = pr.lda;
            if (pr.transA) {
                lda = rowSkipFor<T>(kcMax);
                T *rows = scratch.a.template get<T>((mcMax + W) * lda);
                transposeInto(a, pr.lda, mc, kc, rows, lda);
                a = rows;
            }
            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc);
                packBlock(pr, p0, kc, jc, nc, INT_NV, packedB);
                for (size_t j = 0; j < nc; j += NR)
                    panelTerms(packedB + j * kc, kc, divUp(std::min(NR, nc - j), W), columnTerms + j);
                for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                    const size_t mr = (mc - i) / (rowPanels - r);
                    // Right before their use, when these rows are in L2 already.
                    if (jc == j0)
                        for (size_t x = i; x < i + mr; ++x)
                            rowTerms[x] = rowTerm(a + x * lda, kc);
                    const size_t nextRows = few && !pr.transB ? divUp(kcMax, rowPanels) : 0;
                    ahead.restart(MR * ((kc + nc) * sizeof(T) / CACHE_LINE + 2) +
                                      nextRows * (ncMax * sizeof(T) / CACHE_LINE + 1),
                                  kc);
                    const bool lastPanel = r + 1 == rowPanels;
                    const size_t next = lastPanel ? 0 : i + mr, rows = std::min(MR, mc - next);
                    if (AHEAD & 1)
                        ahead.addRows(a + next * lda, lda * sizeof(T), rows, kc * sizeof(T));
                    if ((AHEAD & 2) && !(lastPanel && jc + ncMax >= j1))
                        ahead.addRows(pr.c(ic + next, lastPanel ? jc + ncMax : jc), pr.ldc * sizeof(T), rows,
                                      nc * sizeof(T));
                    if (nextRows) {
                        const bool sameDepth = jc + ncMax < j1;
                        const size_t p = (sameDepth ? p0 : p0 + kcMax) + r * nextRows;
                        if (p < pr.K)
                            ahead.addRows(pr.b(p, sameDepth ? jc + ncMax : j0), pr.ldb * sizeof(T), nextRows,
                                          ncMax * sizeof(T));
                    }
                    ahead.finish(kc);
                    IntKernels<T>::table[mr - 1](kc, nc, a + i * lda, lda, packedB, rowTerms + i, columnTerms,
                                                 pr.c(ic + i, jc), pr.ldc, p0 != 0, ahead);
                    i += mr;
                }
            }
        }
    }
}
