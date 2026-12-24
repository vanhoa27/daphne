// Blocked GEMM for float and double. Included once per instruction set, inside
// its namespace and target region.
//
// C is stored by rows, so the kernel keeps MR x NR elements of C in registers,
// loads rows of B as vectors and broadcasts elements of A. Loops, outside in:
//
//   pc: KC inner products at a time
//   jc: NC columns; that block of B is packed and stays in L2
//   ir: MR rows; that panel of A stays in L1
//   jr: NR columns, along the rows of C: few pages, and the hardware
//       prefetcher follows them

template <typename T, size_t MR, size_t NV>
void fpKernel(size_t kc, const T *a, size_t rowA, size_t stepA, const T *b, size_t stepB, T *c, size_t ldc,
              typename Simd<T>::Mask last, bool accumulate) {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr size_t W = S::W;

    V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i) {
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::zero();
        prefetchWrite(c + i * ldc);
        if constexpr (NV > 1)
            prefetchWrite(c + i * ldc + (NV - 1) * W);
        prefetchWrite(c + i * ldc + NV * W - 1);
    }

    for (; kc; --kc, a += stepA, b += stepB) {
        V row[NV];
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            row[v] = S::load(b + v * W);
#pragma GCC unroll 32
        for (size_t i = 0; i < MR; ++i) {
            const V x = S::broadcast(a + i * rowA);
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
    using Fn = void (*)(size_t, const T *, size_t, size_t, const T *, size_t, T *, size_t, typename S::Mask, bool);
    static constexpr size_t MR = FP_MR, NV = FP_NV, NR = NV * S::W;

    template <size_t V, size_t... I> static constexpr std::array<Fn, MR> byRows(std::index_sequence<I...>) {
        return {fpKernel<T, I + 1, V>...};
    }
    template <size_t... V> static constexpr std::array<std::array<Fn, MR>, NV> all(std::index_sequence<V...>) {
        return {byRows<V + 1>(std::make_index_sequence<MR>{})...};
    }
    static constexpr auto table = all(std::make_index_sequence<NV>{});
};

// Copies kc x cols of op(B), cols <= W, to one vector per inner index, step
// elements apart. Missing columns become zero.
template <typename T>
void packColumns(const Problem<T> &pr, size_t p0, size_t kc, size_t j, size_t cols, T *dst, size_t step) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    const auto mask = S::firstLanes(cols);
    if (!pr.transB) {
        for (size_t p = 0; p < kc; ++p)
            S::store(dst + p * step, S::load(pr.b(p0 + p, j), mask));
        return;
    }
    for (size_t p = 0; p < kc; p += W) {
        const size_t depth = std::min(W, kc - p);
        const auto depthMask = S::firstLanes(depth);
        typename Lanes<sizeof(T)>::V r[W];
        for (size_t v = 0; v < W; ++v)
            r[v] = v < cols ? Lanes<sizeof(T)>::load(pr.b(p0 + p, j + v), depthMask) : Lanes<sizeof(T)>::zero();
        transposeTile(r);
        for (size_t q = 0; q < depth; ++q)
            Lanes<sizeof(T)>::store(dst + (p + q) * step, r[q]);
    }
}

// Copies rows [i, i + mr) of op(A) so that the elements one step of the kernel
// broadcasts are adjacent. Writes up to W elements past the panel.
template <typename T> void packRows(const Problem<T> &pr, size_t i, size_t mr, size_t p0, size_t kc, T *dst) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    if (pr.transA) {
        if (mr <= W) {
            const auto mask = S::firstLanes(mr);
            for (size_t p = 0; p < kc; ++p)
                S::store(dst + p * mr, S::load(pr.a(i, p0 + p), mask));
        } else {
            for (size_t p = 0; p < kc; ++p)
                std::copy_n(pr.a(i, p0 + p), mr, dst + p * mr);
        }
        return;
    }
    if (mr > W) {
        for (size_t p = 0; p < kc; ++p)
            for (size_t r = 0; r < mr; ++r)
                dst[p * mr + r] = *pr.a(i + r, p0 + p);
        return;
    }
    for (size_t p = 0; p < kc; p += W) {
        const size_t depth = std::min(W, kc - p);
        const auto depthMask = S::firstLanes(depth);
        typename Lanes<sizeof(T)>::V r[W];
        for (size_t v = 0; v < W; ++v)
            r[v] = v < mr ? Lanes<sizeof(T)>::load(pr.a(i + v, p0 + p), depthMask) : Lanes<sizeof(T)>::zero();
        transposeTile(r);
        // Ascending, so that each store repairs what the one before it wrote
        // past its mr elements.
        for (size_t q = 0; q < depth; ++q)
            Lanes<sizeof(T)>::store(dst + (p + q) * mr, r[q]);
    }
}

// Rows of op(A) can be read in place if they do not compete for the same few
// L1 sets, as they do when the row skip is a multiple of 4 KiB.
template <typename T> bool rowsCollide(size_t ld, size_t rows) {
    const size_t sets = 64, bytes = ld * sizeof(T);
    if (bytes % CACHE_LINE)
        return false;
    const size_t distinct = sets / std::gcd(sets, bytes / CACHE_LINE);
    return divUp(rows, distinct) > 4;
}

struct FpScratch {
    Scratch b, a;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <typename T> void fpTile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    using S = Simd<T>;
    using Kernels = FpKernels<T>;
    constexpr size_t W = S::W, MR = Kernels::MR, NR = Kernels::NR;
    static thread_local FpScratch scratch;

    static const Blocking blocking{explore("GEMM_KC", FP_BLOCKING<T>.kc), explore("GEMM_NC", FP_BLOCKING<T>.nc)};
    const size_t passes = divUp(pr.K, blocking.kc), rowPanels = divUp(i1 - i0, MR);
    const size_t kcMax = divUp(pr.K, passes);
    const size_t blocks = divUp(j1 - j0, blocking.nc);
    const size_t ncMax = roundUp(divUp(j1 - j0, blocks), NR);
    const bool copyA = pr.transA || rowsCollide<T>(pr.lda, MR);
    T *packedB = scratch.b.get<T>(kcMax * (ncMax + NR));
    T *packedA = copyA ? scratch.a.get<T>(kcMax * MR + 2 * W) : nullptr;

    for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
        const size_t kc = std::min(kcMax, pr.K - p0);
        for (size_t jc = j0; jc < j1; jc += ncMax) {
            const size_t nc = std::min(ncMax, j1 - jc);
            for (size_t j = 0; j < nc; j += NR) {
                const size_t vectors = divUp(std::min(NR, nc - j), W);
                for (size_t v = 0; v < vectors; ++v)
                    packColumns(pr, p0, kc, jc + j + v * W, std::min(W, nc - j - v * W), packedB + j * kc + v * W,
                                vectors * W);
            }
            // Balanced heights: a last panel of one or two rows would leave
            // most of the multiply-add latency idle.
            for (size_t r = 0, i = i0; r < rowPanels; ++r) {
                const size_t mr = (i1 - i) / (rowPanels - r);
                const T *a = pr.a(i, p0);
                size_t rowA = pr.lda, stepA = 1;
                if (copyA) {
                    packRows(pr, i, mr, p0, kc, packedA);
                    a = packedA;
                    rowA = 1;
                    stepA = mr;
                }
                for (size_t j = 0; j < nc; j += NR) {
                    const size_t cols = std::min(NR, nc - j), vectors = divUp(cols, W);
                    Kernels::table[vectors - 1][mr - 1](kc, a, rowA, stepA, packedB + j * kc, vectors * W,
                                                        pr.c(i, jc + j), pr.ldc,
                                                        S::firstLanes(cols - (vectors - 1) * W), p0 != 0);
                }
                i += mr;
            }
        }
    }
}
