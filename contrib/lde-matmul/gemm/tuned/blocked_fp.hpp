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

// C[MR x NV vectors] = A[MR x kc] * B[kc x NV vectors], or += if accumulate is
// set. A is stored by rows, B is a packed panel.
template <typename T, size_t MR, size_t NV>
void fpKernel(size_t kc, const T *a, size_t lda, const T *b, T *c, size_t ldc, typename Simd<T>::Mask last,
              bool accumulate) {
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

// Loop overhead competes with the multiply-adds for ports; more than 2 steps
// per round gain nothing.
#pragma GCC unroll 2
    for (; kc; --kc, ++a, b += NV * W) {
        V row[NV];
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            row[v] = S::load(b + v * W);
#pragma GCC unroll 32
        for (size_t i = 0; i < MR; ++i) {
            const V x = S::broadcast(a + i * lda);
#pragma GCC unroll 8
            for (size_t v = 0; v < NV; ++v)
                acc[i][v] = S::fma(x, row[v], acc[i][v]);
        }
    }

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
    using Fn = void (*)(size_t, const T *, size_t, const T *, T *, size_t, typename S::Mask, bool);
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
    Scratch b, a;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void fpTile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = Simd<T>;
    using Kernels = FpKernels<T>;
    constexpr size_t W = S::W, NV = Kernels::NV, MR = Kernels::MR, NR = NV * W;
    static thread_local FpScratch scratch;
    static const size_t L2 = explore("GEMM_L2", FP_L2_BYTES) / sizeof(T), KC = explore("GEMM_KC", FP_KC);
    static const size_t MC = explore("GEMM_MC", 1024);

    const size_t M = i1 - i0, N = j1 - j0;
    const size_t mcMax = pr.transA ? divUp(M, divUp(M, MC)) : M;
    const size_t ncTarget = std::min(N, std::max(NR, L2 / std::min(pr.K, KC)));
    const size_t ncMax = roundUp(divUp(N, divUp(N, ncTarget)), NR);
    const size_t kcTarget = N <= ncMax ? std::max(L2 / ncMax, size_t(1)) : KC;
    const size_t kcMax = divUp(pr.K, divUp(pr.K, kcTarget));
    T *packedB = scratch.b.get<T>(kcMax * ncMax);

    for (size_t ic = i0; ic < i1; ic += mcMax) {
        const size_t mc = std::min(mcMax, i1 - ic), rowPanels = divUp(mc, MR);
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
            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc);
                packBlock(pr, p0, kc, jc, nc, NV, packedB);
                // Balanced heights: a last panel of one or two rows would
                // leave most of the multiply-add latency idle.
                for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                    const size_t mr = (mc - i) / (rowPanels - r);
                    for (size_t j = 0; j < nc; j += NR) {
                        const size_t cols = std::min(NR, nc - j), vectors = divUp(cols, W);
                        Kernels::table[vectors - 1][mr - 1](kc, a + i * lda, lda, packedB + j * kc,
                                                            pr.c(ic + i, jc + j), pr.ldc,
                                                            S::firstLanes(cols - (vectors - 1) * W), p0 != 0);
                    }
                    i += mr;
                }
            }
        }
    }
}
