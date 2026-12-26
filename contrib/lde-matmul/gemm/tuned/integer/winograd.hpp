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
// may end right there. Fetches a line of ahead per inner index.
template <typename T, size_t MR, size_t NV>
void winogradKernel(size_t kc, const T *a, size_t lda, const T *b, const T *rowTerms, const T *columnTerms, T *c,
                    size_t ldc, typename Simd<T>::Mask last, bool add, const char *const *ahead) {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr size_t W = S::W;

    V acc[MR][NV];
    const size_t done = winogradRounds(kc, a, lda, b, acc, ahead);
    kc -= done;
    a += done;
    b += done * NV * W;
    ahead += done;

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

template <typename T, size_t ROWS = INT_MR, size_t VECTORS = INT_NV> struct WinogradKernels {
    using S = Simd<T>;
    using Fn = void (*)(size_t, const T *, size_t, const T *, const T *, const T *, T *, size_t, typename S::Mask, bool,
                        const char *const *);
    static constexpr size_t MR = ROWS, NV = VECTORS, NR = NV * S::W;

    template <size_t V, size_t... I> static constexpr std::array<Fn, MR> byRows(std::index_sequence<I...>) {
        return {winogradKernel<T, I + 1, V>...};
    }
    template <size_t... V> static constexpr std::array<std::array<Fn, MR>, NV> all(std::index_sequence<V...>) {
        return {byRows<V + 1>(std::make_index_sequence<MR>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<NV>{});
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
    CopiedRows a;
    Scratch b, terms;
    LineQueue ahead;
};

// Computes columns [j0, j1) of C on the calling thread, for the rows that share gives it.
template <typename T> void winogradTile(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    using S = Simd<T>;
    using Kernels = WinogradKernels<T>;
    constexpr size_t W = S::W, MR = Kernels::MR, NR = Kernels::NR;
    static constinit thread_local WinogradScratch scratch;
    static const Blocking blocking{explore("GEMM_KC", INT_BLOCKING<T>.kc), explore("GEMM_NC", INT_BLOCKING<T>.nc)};
    static const size_t MC = explore("GEMM_MC", 1000), AHEAD = explore("GEMM_AHEAD", 3);
    static const size_t FEW = explore("GEMM_FEW", 192), KCF = explore("GEMM_KCF", 128), NCF = explore("GEMM_NCF", 512);

    // With few rows, loading B takes a large part of the time. Then the next
    // block moves into L2 during the current one, and both have to fit.
    const size_t M = share.mostRows(), N = j1 - j0;
    const bool few = M <= FEW;
    const size_t NC = few ? NCF : blocking.nc, ncMax = roundUp(evenPart(N, NC), NR);
    // A narrow B leaves room in L2 for a deeper block, and then every tile of C is
    // loaded and stored less often.
    const size_t KC = divide(few ? KCF * NCF : blocking.kc * blocking.nc, std::min(ncMax, NC));
    const size_t mcMax = evenPart(M, MC);
    const size_t kcMax = roundUp(evenPart(pr.K, KC), 2);
    T *packedB = scratch.b.template get<T>((kcMax + W) * (ncMax + NR));
    T *columnTerms = scratch.terms.template get<T>(ncMax + NR + mcMax), *rowTerms = columnTerms + ncMax + NR;
    LineQueue &ahead = scratch.ahead;
    ahead.begin(pr.bytes(M, N), packedB, kcMax);

    const size_t blocksOfB = divUp(N, ncMax);
    share.plan<T>(mcMax, divUp(pr.K, kcMax) * blocksOfB, kcMax * ncMax, 12);
    if (pr.transA)
        scratch.a.template begin<T>(share, rowSkipFor<T>(kcMax));

    // Rows of the next block of B to fetch during a row of tiles.
    const size_t nextRows = few && !pr.transB ? divUp(kcMax, divUp(std::min(M, mcMax), MR)) : 0;
    size_t step = 0;
    for (size_t ic = share.firstRow(), rowBlock = 0; rowBlock < divUp(M, mcMax); ++rowBlock, ic += mcMax)
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            for (size_t jc = j0; jc < j1; jc += ncMax, ++step) {
                if (!share.worthPacking(step))
                    continue;
                const size_t nc = std::min(ncMax, j1 - jc);
                // Rows of tiles so far, in this block of B.
                size_t r = 0;
                while (const Rows rows = share.take(step)) {
                    if (r == 0) {
                        packBlock(pr, p0, kc, jc, nc, Kernels::NV, packedB);
                        for (size_t j = 0; j < nc; j += NR)
                            panelTerms(packedB + j * kc, kc, divUp(std::min(NR, nc - j), W), columnTerms + j);
                    }
                    const size_t mc = rows.count(), rowPanels = divUp(mc, MR);
                    const EvenCut heights(mc, rowPanels);
                    const T *a = pr.a(rows.begin, p0);
                    size_t lda = pr.lda;
                    if (pr.transA) {
                        lda = scratch.a.skip();
                        a = scratch.a.template get<T>(share, rows, step / blocksOfB,
                                                      [&](size_t row, size_t count, T *to)
                                                          __attribute__((target(TARGET_ISA))) {
                                                              transposeInto(pr.a(row, p0), pr.lda, count, kc, to, lda);
                                                          });
                    }
                    const bool goesOn =
                        share.shared() && !pr.transA && rows.end + MR <= share.lastRow() && share.owns(rows);
                    for (size_t panel = 0, i = 0; panel < rowPanels; ++panel, ++r) {
                        const size_t mr = heights[panel];
                        // Right before their use, when these rows are in L2 already.
                        if (jc == j0 || share.shared())
                            for (size_t x = i; x < i + mr; ++x)
                                rowTerms[x] = rowTerm(a + x * lda, kc);
                        ahead.restart(MR * ((kc + nc) * sizeof(T) / CACHE_LINE + 2) +
                                          nextRows * (ncMax * sizeof(T) / CACHE_LINE + 1),
                                      kc);
                        // The rows after a chunk are most likely the next chunk.
                        const bool lastPanel = panel + 1 == rowPanels && !goesOn;
                        const size_t next = lastPanel ? 0 : i + mr, height = goesOn ? MR : std::min(MR, mc - next);
                        if (AHEAD & 1)
                            ahead.addRows(lastPanel && !pr.transA ? pr.a(ic, p0) : a + next * lda, lda * sizeof(T),
                                          height, kc * sizeof(T));
                        if ((AHEAD & 2) && !(lastPanel && jc + ncMax >= j1))
                            ahead.addRows(lastPanel ? pr.c(ic, jc + ncMax) : pr.c(rows.begin + next, jc),
                                          pr.ldc * sizeof(T), height, nc * sizeof(T));
                        if (nextRows) {
                            const bool sameDepth = jc + ncMax < j1;
                            const size_t p = (sameDepth ? p0 : p0 + kcMax) + r * nextRows;
                            if (p < pr.K)
                                ahead.addRows(pr.b(p, sameDepth ? jc + ncMax : j0), pr.ldb * sizeof(T), nextRows,
                                              ncMax * sizeof(T));
                        }
                        ahead.finish(kc);
                        for (size_t j = 0; j < nc; j += NR) {
                            const size_t cols = std::min(NR, nc - j), vectors = divUp(cols, W);
                            Kernels::table[vectors - 1][mr - 1](kc, a + i * lda, lda, packedB + j * kc, rowTerms + i,
                                                                columnTerms + j, pr.c(rows.begin + i, jc + j), pr.ldc,
                                                                S::firstLanes(cols - (vectors - 1) * W), p0 != 0,
                                                                ahead.take(kc));
                        }
                        i += mr;
                    }
                    share.finish(rows);
                }
            }
        }
}
