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
// A is read in place, or from a transposed copy. That works for any row skip
// because the tile is only 6 rows high: rows a multiple of 4 KiB apart share one
// L1 set of 8 lines. The taller 14 x 2 tile has to copy A then, which costs more
// than it gains.

// A row of tiles, as wide as the block of B. One call per row instead of one per
// tile: for 64 inner indices, calling takes 7% of the time of a tile.
template <typename T, size_t MR, bool BY_COLUMNS>
void fpKernel(size_t kc, size_t nc, const T *a, size_t lda, const T *packedB, T *c, size_t ldc, bool accumulate,
              RowsAhead &ahead) {
    using S = Simd<T>;
    constexpr size_t W = S::W, NR = FP_NV * W;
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
    using Fn = void (*)(size_t, size_t, const T *, size_t, const T *, T *, size_t, bool, RowsAhead &);
    static constexpr size_t MR = FP_MR;
    template <size_t... I> static constexpr std::array<Fn, MR> make(std::index_sequence<I...>) {
        return {fpKernel<T, I + 1, BY_COLUMNS>...};
    }
    static constexpr auto table = make(std::make_index_sequence<MR>{});
};

struct FpScratch {
    Scratch b, a;
    RowsAhead ahead;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void fpDriver(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = Simd<T>;
    constexpr size_t W = S::W, NV = FP_NV, MR = FP_MR, NR = NV * W;
    static thread_local FpScratch scratch;
    static const size_t L2 = explore("GEMM_L2", FP_L2_BYTES) / sizeof(T), KC = explore("GEMM_KC", FP_KC);
    static const size_t MC = explore("GEMM_MC", 1024);

    const size_t M = i1 - i0, N = j1 - j0;
    static const size_t FEW = explore("GEMM_FEW", FP_FEW<T>), WIDE = explore("GEMM_WIDE", 1);
    if (M <= FEW)
        return fewRows<FpStreamKernels<T>>(pr, i0, i1, j0, j1);
    if constexpr (HAS_WIDE)
        if (WIDE && wideIsCheaper(pr, M))
            return wideDriver(pr, i0, i1, j0, j1);
    static const size_t INPLACE = explore("GEMM_INPLACE", 1);
    const size_t apart = pr.lda * sizeof(T);
    const bool byColumns = pr.transA && (INPLACE == 2 || (INPLACE == 1 && std::min(apart & -apart, size_t(4096)) <= 256));
    const bool copyA = pr.transA && !byColumns;
    const size_t mcMax = copyA ? divUp(M, divUp(M, MC)) : M;
    const size_t ncTarget = std::min(N, std::max(NR, L2 / std::min(pr.K, KC)));
    const size_t ncMax = roundUp(divUp(N, divUp(N, ncTarget)), NR);
    const size_t kcTarget = N <= ncMax ? std::max(L2 / ncMax, size_t(1)) : KC;
    const size_t kcMax = divUp(pr.K, divUp(pr.K, kcTarget));
    T *packedB = scratch.b.get<T>(kcMax * ncMax);
    RowsAhead &ahead = scratch.ahead;
    // Otherwise everything is in L2 anyway.
    static const size_t CACHED = explore("GEMM_CACHED", 512 << 10);
    const bool useful = pr.bytes(M, N) > CACHED;

    for (size_t ic = i0; ic < i1; ic += mcMax) {
        const size_t mc = std::min(mcMax, i1 - ic), rowPanels = divUp(mc, MR);
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            const T *a = pr.a(ic, p0);
            size_t lda = pr.lda;
            if (copyA) {
                lda = rowSkipFor<T>(kcMax);
                T *rows = scratch.a.get<T>((mcMax + W) * lda);
                transposeInto(a, pr.lda, mc, kc, rows, lda);
                a = rows;
            }
            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc);
                packBlock(pr, p0, kc, jc, nc, NV, packedB);
                // Six rows by columns are in one line, or in the next one, which the
                // rows before have fetched already.
                const RowsAhead::Part nextOfA = byColumns ? RowsAhead::Part{lda * sizeof(T), kc, 1}
                                                          : RowsAhead::Part{lda * sizeof(T), std::min(mc, MR), kc * sizeof(T)};
                ahead.plan(useful, divUp(nc, NR), kc / 2, nextOfA,
                           {pr.ldc * sizeof(T), std::min(mc, MR), nc * sizeof(T)});
                // Balanced heights: a last panel of one or two rows would
                // leave most of the multiply-add latency idle.
                for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                    const size_t mr = (mc - i) / (rowPanels - r);
                    const bool lastPanel = r + 1 == rowPanels, lastBlock = jc + ncMax >= j1;
                    if (!lastPanel) {
                        // Always the same number of rows, or it takes a new plan.
                        const size_t next = std::min(i + mr, mc - std::min(mc, MR));
                        ahead.next(byColumns ? a + next + std::min(mc, MR) - 1 : a + next * lda, pr.c(ic + next, jc));
                    } else if (!lastBlock)
                        ahead.next(a, pr.c(ic, jc + ncMax));
                    else if (p0 + kcMax < pr.K)
                        ahead.next(copyA ? a : pr.a(ic, p0 + kcMax), pr.c(ic, j0));
                    else
                        ahead.next(a, pr.c(ic, jc));
                    const auto &kernels = byColumns ? FpKernels<T, true>::table : FpKernels<T, false>::table;
                    kernels[mr - 1](kc, nc, byColumns ? a + i : a + i * lda, lda, packedB, pr.c(ic + i, jc), pr.ldc,
                                    p0 != 0, ahead);
                    i += mr;
                }
            }
        }
    }
}
