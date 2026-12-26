// GEMM when C has few rows. Included once per instruction set, inside its
// namespace and target region.
//
// With M rows, an element of B is used only M times. Loading, packing and reading
// it back from L2 then takes as long as computing. Here B is not packed. The
// kernel holds DEPTH rows by one vector of B in registers and goes over all rows
// of A and C with them, so B is loaded exactly once, along its rows, which is how
// memory delivers it fastest.
//
// The price is one load and store of C for every DEPTH inner indices, out of L2 if
// the rows are long: about 9 cycles, where the multiply-adds of a float row take
// 11. So this only pays for few rows, or if DEPTH is not exceeded.

// C[ROWS x 1] += A[ROWS x DEPTH] * row[DEPTH x 1], for as many times ROWS as fit
// into the M rows left. Neighbouring multiply-adds belong to different rows, so
// they do not wait for each other. With fewer rows and longer chains per row, the
// scheduler (97 entries) could not look far enough ahead to fill both ports.
template <typename T, size_t DEPTH, size_t ROWS>
[[gnu::always_inline]] inline void streamRows(size_t &M, const T *&a, const typename Simd<T>::V (&row)[DEPTH], T *&c,
                                              size_t ldc, typename Simd<T>::Mask mask, bool accumulate) {
    using S = Simd<T>;
    for (; M >= ROWS; M -= ROWS, a += ROWS * DEPTH, c += ROWS * ldc) {
        typename S::V sum[ROWS];
#pragma GCC unroll 8
        for (size_t i = 0; i < ROWS; ++i)
            sum[i] = accumulate ? S::load(c + i * ldc, mask) : S::zero();
#pragma GCC unroll 32
        for (size_t p = 0; p < DEPTH; ++p)
#pragma GCC unroll 8
            for (size_t i = 0; i < ROWS; ++i)
                sum[i] = S::fma(S::broadcast(a + i * DEPTH + p), row[p], sum[i]);
#pragma GCC unroll 8
        for (size_t i = 0; i < ROWS; ++i)
            S::store(c + i * ldc, sum[i], mask);
    }
}

// C[M x n] = A[M x DEPTH] * B[DEPTH x n], or += if accumulate is set. A is compact. The
// first vector only covers so many columns.
template <typename T, size_t DEPTH>
void fpStreamKernel(size_t M, size_t n, size_t first, const T *a, const T *, const T *b, size_t ldb, T *c, size_t ldc,
                    bool accumulate) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    for (size_t j = 0, width = first; j < n; j += width, width = W) {
        const auto mask = S::firstLanes(std::min(width, n - j));
        typename S::V row[DEPTH];
#pragma GCC unroll 32
        for (size_t p = 0; p < DEPTH; ++p) {
            row[p] = S::load(b + p * ldb + j, mask);
            _mm_prefetch(reinterpret_cast<const char *>(b + p * ldb + j) + STREAM_AHEAD_BYTES, _MM_HINT_T0);
        }
        size_t left = M;
        const T *x = a;
        T *y = c + j;
        streamRows<T, DEPTH, 8>(left, x, row, y, ldc, mask, accumulate);
        streamRows<T, DEPTH, 4>(left, x, row, y, ldc, mask, accumulate);
        streamRows<T, DEPTH, 2>(left, x, row, y, ldc, mask, accumulate);
        streamRows<T, DEPTH, 1>(left, x, row, y, ldc, mask, accumulate);
    }
}

// The same for integers modulo 2^32 and 2^64, with Winograd's inner product, see
// winograd.hpp. An odd last row of B is multiplied the ordinary way.
template <typename T, size_t DEPTH>
void intStreamKernel(size_t M, size_t n, size_t first, const T *a, const T *rowTerms, const T *b, size_t ldb, T *c,
                     size_t ldc, bool accumulate) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    for (size_t j = 0, width = first; j < n; j += width, width = W) {
        const auto mask = S::firstLanes(std::min(width, n - j));
        typename S::V row[DEPTH], columnTerm = S::zero();
#pragma GCC unroll 32
        for (size_t p = 0; p < DEPTH; ++p) {
            row[p] = S::load(b + p * ldb + j, mask);
            _mm_prefetch(reinterpret_cast<const char *>(b + p * ldb + j) + STREAM_AHEAD_BYTES, _MM_HINT_T0);
        }
#pragma GCC unroll 16
        for (size_t p = 0; p + 1 < DEPTH; p += 2)
            columnTerm = S::add(columnTerm, S::mul(row[p], row[p + 1]));
        const T *x = a;
        T *y = c + j;
        for (size_t i = 0; i < M; ++i, x += DEPTH, y += ldc) {
            auto sum =
                S::sub(accumulate ? S::load(y, mask) : S::zero(), S::add(columnTerm, S::broadcast(rowTerms + i)));
#pragma GCC unroll 16
            for (size_t p = 0; p + 1 < DEPTH; p += 2)
                sum = S::add(sum,
                             S::mul(S::add(row[p + 1], S::broadcast(x + p)), S::add(row[p], S::broadcast(x + p + 1))));
            if constexpr (DEPTH % 2)
                sum = S::add(sum, S::mul(row[DEPTH - 1], S::broadcast(x + DEPTH - 1)));
            S::store(y, sum, mask);
        }
    }
}

template <typename T> struct FpStreamKernels {
    using Element = T;
    using Fn = void (*)(size_t, size_t, size_t, const T *, const T *, const T *, size_t, T *, size_t, bool);
    static constexpr size_t DEPTH = FP_STREAM_DEPTH;
    static T term(const T *, size_t) { return 0; }
    template <size_t... D> static constexpr std::array<Fn, DEPTH> make(std::index_sequence<D...>) {
        return {fpStreamKernel<T, D + 1>...};
    }
    static constexpr auto table = make(std::make_index_sequence<DEPTH>{});
};

template <typename T> struct IntStreamKernels {
    using Element = T;
    using Fn = void (*)(size_t, size_t, size_t, const T *, const T *, const T *, size_t, T *, size_t, bool);
    static constexpr size_t DEPTH = INT_STREAM_DEPTH;
    static T term(const T *row, size_t depth) { return rowTerm(row, depth); }
    template <size_t... D> static constexpr std::array<Fn, DEPTH> make(std::index_sequence<D...>) {
        return {intStreamKernel<T, D + 1>...};
    }
    static constexpr auto table = make(std::make_index_sequence<DEPTH>{});
};

struct StreamScratch {
    Scratch a, b, terms;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
template <class Kernels, typename T = typename Kernels::Element>
void fewRows(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    constexpr size_t W = Simd<T>::W, DEPTH = Kernels::DEPTH;
    static constinit thread_local StreamScratch scratch;
    static const size_t STRIP = explore("GEMM_STRIP", 384 << 10) / sizeof(T), SMC = explore("GEMM_SMC", 0);

    const size_t N = j1 - j0, groups = divUp(pr.K, DEPTH);
    const EvenCut depths(pr.K, groups);
    // The kernel moves along all of its rows of C at once, and the hardware prefetcher
    // follows only 32. So it gets fewer at a time if loading C is what takes the time:
    // with very few inner indices, or if C is not in L2, for integers in memory. Otherwise
    // that is no gain, since B is read again for each chunk.
    constexpr bool FLOATS = std::is_floating_point_v<T>;
    const bool fewInner = pr.K <= 10, farC = pr.M * pr.N * sizeof(T) > (FLOATS ? 800 << 10 : 8 << 20);
    const size_t chunk = (sizeof(T) == 4 ? 24 : 16) + (FLOATS && !fewInner ? 8 : 0);
    const size_t mcMax = evenPart(i1 - i0, SMC ? SMC : groups == 1 && (fewInner || farC) ? chunk : SIZE_MAX);
    const size_t ncMax = roundUp(divUp(N, divUp(mcMax * N, STRIP)), W);
    const size_t rowB = rowSkipFor<T>(groups == 1 ? N : ncMax);
    // Every vector of C is loaded and stored only for these few inner indices.
    const size_t toLine = columnsToLine(pr.c(i0, j0), pr.ldc, N, W, 1, FLOATS ? 8 : 48);
    // Compact, because rows a multiple of 4 KiB apart would share an L1 set, and
    // the kernel goes over all of them for every vector of B.
    T *a = scratch.a.template get<T>(mcMax * pr.K), *terms = scratch.terms.template get<T>(mcMax * groups);
    T *transposed = pr.transB ? scratch.b.template get<T>((DEPTH + W) * rowB) : nullptr;
    // With one group of inner indices, B is transposed once for all rows.
    if (pr.transB && groups == 1)
        transposeInto(pr.b(0, j0), pr.ldb, pr.K, N, transposed, rowB);

    for (size_t ic = i0; ic < i1; ic += mcMax) {
        const size_t M = std::min(mcMax, i1 - ic);
        for (size_t g = 0, p0 = 0; g < groups; ++g) {
            const size_t depth = depths[g];
            T *out = a + M * p0;
            for (size_t i = 0; i < M; ++i, out += depth) {
                for (size_t p = 0; p < depth; ++p)
                    out[p] = *pr.a(ic + i, p0 + p);
                terms[g * M + i] = Kernels::term(out, depth);
            }
            p0 += depth;
        }
        for (size_t jc = j0, nc; jc < j1; jc += nc) {
            const size_t first = jc == j0 ? toLine : W;
            nc = std::min(ncMax - W + first, j1 - jc);
            for (size_t g = 0, p0 = 0; g < groups; ++g) {
                const size_t depth = depths[g];
                const T *b = pr.b(p0, jc);
                size_t ldb = pr.ldb;
                if (pr.transB) {
                    if (groups > 1)
                        transposeInto(b, pr.ldb, depth, nc, transposed, rowB);
                    b = groups > 1 ? transposed : transposed + (jc - j0);
                    ldb = rowB;
                }
                Kernels::table[depth - 1](M, nc, first, a + M * p0, terms + g * M, b, ldb, pr.c(ic, jc), pr.ldc,
                                          p0 != 0);
                p0 += depth;
            }
        }
    }
}
