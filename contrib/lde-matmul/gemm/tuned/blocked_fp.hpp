// Blocked GEMM for float and double. Included once per instruction set, inside
// its namespace and target region.
//
// C is stored by rows, so the kernel keeps a tile of C in registers, loads rows
// of B as vectors and broadcasts elements of A. Loops, outside in:
//
//   pc: KC inner products at a time
//   jc: NC columns; that block of B is packed and stays in L2
//   ir: MR rows
//   jr: NR columns, along the rows of C: few pages, and the hardware
//       prefetcher follows them
//
// A is read in place. That works for any row skip because the tile is only 6 rows
// high: rows a multiple of 4 KiB apart share one L1 set of 8 lines. The taller
// 14 x 2 tile has to copy A then, which costs more than it gains. Only at 64 KiB, where
// they also share a set of L2, A is copied. A transposed A is, unless readsByColumns() says
// otherwise.

// A row of tiles, as wide as the block of B. One call per row instead of one per
// tile: for 64 inner indices, calling takes 7% of the time of a tile.
//
// If first is not zero, so many columns come before the full tiles in one of their own,
// with a panel of one vector.
template <typename T, size_t MR, bool BY_COLUMNS>
void fpKernel(size_t kc, size_t first, size_t nc, const T *a, size_t lda, const T *packedB, T *c, size_t ldc,
              bool accumulate, RowsAhead &ahead) {
    using S = Simd<T>;
    constexpr size_t W = S::W, NR = FP_NV * W;
    if (first) {
        fpTile<T, MR, 1, BY_COLUMNS>(kc, a, lda, packedB, c, ldc, S::firstLanes(first), accumulate, ahead.take());
        packedB += kc * W;
        c += first;
        nc -= first;
    }
    size_t j = 0;
    for (; j + NR <= nc; j += NR)
        fpTile<T, MR, FP_NV, BY_COLUMNS>(kc, a, lda, packedB + j * kc, c + j, ldc, S::firstLanes(W), accumulate,
                                         ahead.take());
    if (j == nc)
        return;
    const size_t vectors = divUp(nc - j, W);
    const auto last = S::firstLanes(nc - j - (vectors - 1) * W);
    withConstant<FP_NV>(vectors, [&]<size_t NV>(Constant<NV>) __attribute__((target(TARGET_ISA))) {
        fpTile<T, MR, NV, BY_COLUMNS>(kc, a, lda, packedB + j * kc, c + j, ldc, last, accumulate, ahead.take());
    });
}

template <typename T, bool BY_COLUMNS> struct FpKernels {
    using Fn = void (*)(size_t, size_t, size_t, const T *, size_t, const T *, T *, size_t, bool, RowsAhead &);
    static constexpr size_t MR = FP_MR;
    template <size_t... I> static constexpr std::array<Fn, MR> make(std::index_sequence<I...>) {
        return {fpKernel<T, I + 1, BY_COLUMNS>...};
    }
    static constexpr auto table = make(std::make_index_sequence<MR>{});
};

// Whether to read a transposed A in place. A tile takes six neighbours from each of
// kc stored rows, which saves the copy but touches kc pages. More than the 64 entries
// of the first TLB cost more than the copy does, unless C has so few columns that the
// copy is hardly used. Fitted to 230 shapes, reaches 99.6% of the better way.
template <typename T> bool readsByColumns(const Problem<T> &pr, size_t cols) {
    static const size_t INPLACE = explore("GEMM_INPLACE", 1);
    if (INPLACE != 1)
        return pr.transA && INPLACE;
    // Rows a large power of two apart share few sets of L1.
    const bool collide = pr.lda * sizeof(T) % 2048 == 0;
    return pr.transA && !collide && (pr.K <= 48 || (cols <= 130 && pr.K <= 400));
}

// Whether rows of A fall into about the same sets of L2, because their distance is close to
// a multiple of 64 KiB. The packed block of B takes most of the ways there already. If a row
// is used for enough columns, a compact copy costs less than fetching it again and again:
// double at 8192 11.2 -> 13.0 products per cycle, float at 16384 22.8 -> 26.6.
template <typename T> bool rowsShareL2(const Problem<T> &pr, size_t cols) {
    static const size_t SETS = explore("GEMM_SETS", 64 << 10), FROM = explore("GEMM_COPYFROM", 200);
    const size_t beyond = pr.lda * sizeof(T) % SETS;
    return !pr.transA && std::min(beyond, SETS - beyond) <= 512 && cols >= FROM;
}

// How large a packed block of B may be. With many threads, loading A and C takes longer, and
// both are loaded less often if B takes more of L2: 1.5 to 3% faster with 24. One thread gains
// nothing, flat products lose, and so do those with a copy of A in L2.
inline size_t fpBlockBytes(size_t threads, size_t K, bool copyA) {
    static const size_t FEW = explore("GEMM_L2", FP_L2_BYTES), MANY = explore("GEMM_L2", FP_L2_BYTES + (128 << 10));
    return threads <= 8 || K < FP_KC || copyA ? FEW : MANY;
}

struct FpScratch {
    Scratch b;
    CopiedRows a;
    RowsAhead ahead;
};

// Computes columns [j0, j1) of C on the calling thread, for the rows that share gives it.
template <typename T> void fpDriver(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    using S = Simd<T>;
    constexpr size_t W = S::W, NV = FP_NV, MR = FP_MR, NR = NV * W;
    static constinit thread_local FpScratch scratch;
    static const size_t KC = explore("GEMM_KC", FP_KC);
    static const size_t MC = explore("GEMM_MC", 1024);

    const size_t M = share.mostRows(), N = j1 - j0;
    const bool byColumns = readsByColumns(pr, N), copyA = pr.transA ? !byColumns : rowsShareL2(pr, N);
    const size_t L2 = fpBlockBytes(pr.threads, pr.K, copyA) / sizeof(T);
    const size_t mcMax = copyA ? evenPart(M, MC) : M;
    const size_t ncTarget = std::min(N, std::max(NR, divide(L2, std::min(pr.K, KC))));
    const size_t ncMax = roundUp(evenPart(N, ncTarget), NR);
    const size_t kcTarget = N <= ncMax ? std::max(divide(L2, ncMax), size_t(1)) : KC;
    const size_t kcMax = evenPart(pr.K, kcTarget);
    // A tile loads and stores its part of C once for kc inner indices. Doing that in whole
    // cache lines pays off if there are not too many of them, or enough columns to make up
    // for one more vector.
    const size_t toLine = columnsToLine(pr.c(0, j0), pr.ldc, N, W, NV, std::max(size_t(8), kcMax / 4));
    const size_t firstColumns = toLine < W ? toLine : 0;
    T *packedB = scratch.b.get<T>(kcMax * (ncMax + W));
    RowsAhead &ahead = scratch.ahead;
    // Otherwise everything is in L2 anyway.
    static const size_t CACHED = explore("GEMM_CACHED", 512 << 10);
    const bool useful = pr.bytes(M, N) > CACHED;

    const size_t blocksOfB = divUp(N - firstColumns, ncMax);
    // Tall tiles have up to 24 rows.
    share.plan<T>(mcMax, divUp(pr.K, kcMax) * blocksOfB, kcMax * ncMax, N <= FP_TALL_NV * W ? 24 : 12);
    if (copyA)
        scratch.a.begin<T>(share, rowSkipFor<T>(kcMax));

    size_t step = 0;
    for (size_t ic = share.firstRow(), rowBlock = 0; rowBlock < divUp(M, mcMax); ++rowBlock, ic += mcMax)
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            for (size_t jc = j0, nc; jc < j1; jc += nc, ++step) {
                const size_t first = jc == j0 ? firstColumns : 0;
                nc = std::min(ncMax + first, j1 - jc);
                if (!share.worthPacking(step))
                    continue;
                const size_t vectors = divUp(nc, W);
                bool packed = false;
                while (const Rows rows = share.take(step)) {
                    if (!packed) {
                        if (first)
                            packBlock(pr, p0, kc, jc, first, NV, packedB);
                        packBlock(pr, p0, kc, jc + first, nc - first, NV, packedB + (first ? kc * W : 0));
                        packed = true;
                    }
                    const size_t mc = rows.count();
                    const T *a = pr.a(rows.begin, p0);
                    size_t lda = pr.lda;
                    if (copyA) {
                        lda = scratch.a.skip();
                        a = scratch.a.get<T>(share, rows, step / blocksOfB,
                                             [&](size_t row, size_t count, T *to) __attribute__((target(TARGET_ISA))) {
                                                 pr.transA ? transposeInto(pr.a(row, p0), pr.lda, count, kc, to, lda)
                                                           : copyRows(pr.a(row, p0), pr.lda, count, kc, to, lda);
                                             });
                    }
                    // First the tall tiles, if C is so narrow, then the usual ones.
                    const size_t tall = vectors <= FP_TALL_NV && !byColumns && !first ? 24 / vectors : 0;
                    const size_t tallTiles = tall ? divide(mc, tall) : 0, rest = mc - tallTiles * tall;
                    const size_t rowPanels = tallTiles + divUp(rest, MR);
                    const EvenCut heights(rest, rowPanels - tallTiles);

                    // Of six rows by columns, only the line of the last one: the others are in the
                    // same, or the rows before have fetched it. A tall tile has too many rows
                    // to fetch, but the hardware follows them after a start.
                    const size_t height = tallTiles ? tall : std::min(mc, MR), rowOfA = kc * sizeof(T);
                    const RowsAhead::Part nextOfA{lda * sizeof(T), byColumns ? kc : height,
                                                  byColumns   ? 1
                                                  : tallTiles ? std::min(rowOfA, 3 * CACHE_LINE)
                                                              : rowOfA};
                    ahead.plan(useful, divUp(nc - first, NR) + (first > 0), kc / 2, nextOfA,
                               {pr.ldc * sizeof(T), height, nc * sizeof(T)});
                    // The rows after a chunk are most likely the next chunk.
                    const bool goesOn =
                        share.shared() && !copyA && rows.end + MR <= share.lastRow() && share.owns(rows);
                    for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                        const bool isTall = r < tallTiles;
                        const size_t mr = isTall ? tall : heights[r - tallTiles];
                        const bool lastPanel = r + 1 == rowPanels, lastBlock = jc + nc >= j1;
                        if (!lastPanel || goesOn) {
                            // Always the same number of rows, or it takes a new plan.
                            const size_t next = goesOn ? i + mr : std::min(i + mr, mc - std::min(mc, MR));
                            ahead.next(byColumns ? a + next + std::min(mc, MR) - 1 : a + next * lda,
                                       pr.c(rows.begin + next, jc));
                        } else {
                            // The own first rows in the next step.
                            const size_t p = lastBlock && p0 + kcMax < pr.K ? p0 + kcMax : p0;
                            ahead.next(copyA ? a : pr.a(ic, p), pr.c(ic, !lastBlock ? jc + nc : p > p0 ? j0 : jc));
                        }
                        const T *tileOfA = byColumns ? a + i : a + i * lda;
                        T *c = pr.c(rows.begin + i, jc);
                        i += mr;
                        if constexpr (FP_TALL_NV > 0)
                            if (isTall) {
                                const auto last = S::firstLanes(nc - (vectors - 1) * W);
                                withConstant<FP_TALL_NV>(vectors, [&]<size_t V>(
                                                                      Constant<V>) __attribute__((target(TARGET_ISA))) {
                                    fpTallTile<T, V>(kc, tileOfA, lda, packedB, c, pr.ldc, last, p0 != 0, ahead.take());
                                });
                                continue;
                            }
                        const auto &kernels = byColumns ? FpKernels<T, true>::table : FpKernels<T, false>::table;
                        kernels[mr - 1](kc, first, nc, tileOfA, lda, packedB, c, pr.ldc, p0 != 0, ahead);
                    }
                    share.finish(rows);
                }
            }
        }
}
