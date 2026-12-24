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

// One inner index: acc += A[:, p] * B[p, :].
template <typename T, size_t MR, size_t NV>
[[gnu::always_inline]] inline void fpStep(const T *a, size_t lda, const T *b, typename Simd<T>::V (&acc)[MR][NV]) {
    using S = Simd<T>;
    typename S::V row[NV];
#pragma GCC unroll 8
    for (size_t v = 0; v < NV; ++v)
        row[v] = S::load(b + v * S::W);
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i) {
        const auto x = S::broadcast(a + i * lda);
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::fma(x, row[v], acc[i][v]);
    }
}

// C[MR x NV vectors] = A[MR x kc] * B[kc x NV vectors], or += if accumulate is
// set. A is stored by rows, B is a packed panel. Fetches kc / 2 lines of ahead.
template <typename T, size_t MR, size_t NV>
void fpKernel(size_t kc, const T *a, size_t lda, const T *b, T *c, size_t ldc, typename Simd<T>::Mask last,
              bool accumulate, const char *const *ahead) {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr size_t W = S::W;

    V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::zero();
    for (size_t i = 0; i < MR; ++i) {
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            prefetchWrite(c + i * ldc + v * W);
        prefetchWrite(c + i * ldc + NV * W - 1);
    }

    // Two steps per round, because loop overhead competes with the multiply-adds
    // for ports. More steps gain nothing.
    for (; kc >= 2; kc -= 2, a += 2, b += 2 * NV * W, ++ahead) {
        fetchLine(*ahead);
        fpStep(a, lda, b, acc);
        fpStep(a + 1, lda, b + NV * W, acc);
    }
    if (kc)
        fpStep(a, lda, b, acc);

#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i, c += ldc) {
#pragma GCC unroll 8
        for (size_t v = 0; v + 1 < NV; ++v)
            S::store(c + v * W, accumulate ? S::add(acc[i][v], S::load(c + v * W)) : acc[i][v]);
        T *end = c + (NV - 1) * W;
        S::store(end, accumulate ? S::add(acc[i][NV - 1], S::load(end, last)) : acc[i][NV - 1], last);
    }
}

template <typename T> struct FpKernels {
    using S = Simd<T>;
    using Fn = void (*)(size_t, const T *, size_t, const T *, T *, size_t, typename S::Mask, bool, const char *const *);
    static constexpr size_t MR = FP_MR, NV = FP_NV;

    template <size_t V, size_t... I> static constexpr std::array<Fn, MR> byRows(std::index_sequence<I...>) {
        return {fpKernel<T, I + 1, V>...};
    }
    template <size_t... V> static constexpr std::array<std::array<Fn, MR>, NV> all(std::index_sequence<V...>) {
        return {byRows<V + 1>(std::make_index_sequence<MR>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<NV>{});
};

struct FpScratch {
    Scratch b, a, compact;
    LineQueue ahead;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void fpTile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = Simd<T>;
    using Kernels = FpKernels<T>;
    constexpr size_t W = S::W, NV = Kernels::NV, MR = Kernels::MR, NR = NV * W;
    static thread_local FpScratch scratch;
    static const size_t L2 = explore("GEMM_L2", FP_L2_BYTES) / sizeof(T), KC = explore("GEMM_KC", FP_KC);
    static const size_t MC = explore("GEMM_MC", 1024), AHEAD = explore("GEMM_AHEAD", 3);
    static const size_t EARLY = explore("GEMM_EARLY", 16);

    const size_t M = i1 - i0, N = j1 - j0;
    static const size_t FEW = explore("GEMM_FEW", 16);
    if (M <= FEW)
        return fewRows<FpStreamKernels<T>>(pr, i0, i1, j0, j1);
    const size_t mcMax = pr.transA ? divUp(M, divUp(M, MC)) : M;
    const size_t ncTarget = std::min(N, std::max(NR, L2 / std::min(pr.K, KC)));
    const size_t ncMax = roundUp(divUp(N, divUp(N, ncTarget)), NR);
    const size_t kcTarget = N <= ncMax ? std::max(L2 / ncMax, size_t(1)) : KC;
    const size_t kcMax = divUp(pr.K, divUp(pr.K, kcTarget));
    T *packedB = scratch.b.get<T>(kcMax * ncMax);

    for (size_t ic = i0; ic < i1; ic += mcMax) {
        const size_t mc = std::min(mcMax, i1 - ic);
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            const T *a = pr.a(ic, p0);
            size_t lda = pr.lda;
            if (pr.transA) {
                lda = rowSkipFor<T>(kcMax);
                T *rows = scratch.a.get<T>((mcMax + W) * lda);
                transposeInto(a, pr.lda, mc, kc, rows, lda);
                a = rows;
            }
            // Memory delivers B so slowly that the packing loop can compute the
            // first rows of C on the side.
            const size_t early = pr.transB || mc < EARLY ? 0 : EARLY;
            const size_t groups = divUp(kc, FP_STREAM_DEPTH);
            T *compact = scratch.compact.get<T>(early * kc);
            for (size_t g = 0, p = 0; g < groups && early; ++g) {
                const size_t depth = (kc - p) / (groups - g);
                for (size_t i = 0; i < early; ++i)
                    std::copy_n(a + i * lda + p, depth, compact + early * p + i * depth);
                p += depth;
            }
            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc);
                if (early)
                    for (size_t g = 0, p = 0; g < groups; ++g) {
                        const size_t depth = (kc - p) / (groups - g);
                        FpPackKernels<T>::table[depth - 1](early, nc, compact + early * p, pr.b(p0 + p, jc), pr.ldb,
                                                           pr.c(ic, jc), pr.ldc, p0 + p != 0, packedB, p, kc);
                        p += depth;
                    }
                else
                    packBlock(pr, p0, kc, jc, nc, NV, packedB);
                // Balanced heights: a last panel of one or two rows would
                // leave most of the multiply-add latency idle.
                const size_t rowPanels = divUp(mc - early, MR);
                for (size_t r = 0, i = early; r < rowPanels; ++r) {
                    const size_t mr = (mc - i) / (rowPanels - r);
                    LineQueue &ahead = scratch.ahead;
                    ahead.restart(MR * ((kc + nc) * sizeof(T) / CACHE_LINE + 2), kc / 2);
                    const bool lastPanel = r + 1 == rowPanels;
                    const size_t next = lastPanel ? early : i + mr, rows = std::min(MR, mc - next);
                    if (AHEAD & 1)
                        ahead.addRows(a + next * lda, lda * sizeof(T), rows, kc * sizeof(T));
                    if ((AHEAD & 2) && !(lastPanel && jc + ncMax >= j1))
                        ahead.addRows(pr.c(ic + next, lastPanel ? jc + ncMax : jc), pr.ldc * sizeof(T), rows,
                                      nc * sizeof(T));
                    ahead.finish(a, kc / 2);
                    for (size_t j = 0; j < nc; j += NR) {
                        const size_t cols = std::min(NR, nc - j), vectors = divUp(cols, W);
                        Kernels::table[vectors - 1][mr - 1](kc, a + i * lda, lda, packedB + j * kc,
                                                            pr.c(ic + i, jc + j), pr.ldc,
                                                            S::firstLanes(cols - (vectors - 1) * W), p0 != 0,
                                                            ahead.take(kc / 2));
                    }
                    i += mr;
                }
            }
        }
    }
}
