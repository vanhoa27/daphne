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
// 11. So this only pays for up to 16 rows of floats, 8 of int32 and 24 of int64;
// for more, the packed kernels are faster.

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

// C[M x n] = A[M x DEPTH] * B[DEPTH x n], or += if accumulate is set. A is compact.
template <typename T, size_t DEPTH>
void fpStreamKernel(size_t M, size_t n, const T *a, const T *, const T *b, size_t ldb, T *c, size_t ldc, bool accumulate) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    for (size_t j = 0; j < n; j += W) {
        const auto mask = S::firstLanes(std::min(W, n - j));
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

// The same, but also packs the rows of B into panels of NV vectors for the kernel
// that computes the other rows of C. packed points to the first of these rows in
// the first panel; panels are panelStep apart and the last one may be narrower.
template <typename T, size_t DEPTH>
void fpPackKernel(size_t M, size_t n, const T *a, const T *b, size_t ldb, T *c, size_t ldc, bool accumulate, T *packed,
                  size_t depthBefore, size_t kc) {
    using S = Simd<T>;
    constexpr size_t W = S::W, NV = FP_NV;
    const size_t vectors = divUp(n, W);
    for (size_t v = 0; v < vectors; ++v) {
        const size_t j = v * W, inPanel = v % NV, first = v - inPanel, width = std::min(NV, vectors - first) * W;
        T *out = packed + first * W * kc + depthBefore * width + inPanel * W;
        const auto mask = S::firstLanes(std::min(W, n - j));
        typename S::V row[DEPTH];
#pragma GCC unroll 32
        for (size_t p = 0; p < DEPTH; ++p) {
            row[p] = S::load(b + p * ldb + j, mask);
            // The same columns of the next rows, a whole pass ahead.
            _mm_prefetch(reinterpret_cast<const char *>(b + (p + DEPTH) * ldb + j), _MM_HINT_T0);
            S::store(out + p * width, row[p]);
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
void intStreamKernel(size_t M, size_t n, const T *a, const T *rowTerms, const T *b, size_t ldb, T *c, size_t ldc,
                     bool accumulate) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    for (size_t j = 0; j < n; j += W) {
        const auto mask = S::firstLanes(std::min(W, n - j));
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
            auto sum = S::sub(accumulate ? S::load(y, mask) : S::zero(), S::add(columnTerm, S::broadcast(rowTerms + i)));
#pragma GCC unroll 16
            for (size_t p = 0; p + 1 < DEPTH; p += 2)
                sum = S::add(sum, S::mul(S::add(row[p + 1], S::broadcast(x + p)),
                                         S::add(row[p], S::broadcast(x + p + 1))));
            if constexpr (DEPTH % 2)
                sum = S::add(sum, S::mul(row[DEPTH - 1], S::broadcast(x + DEPTH - 1)));
            S::store(y, sum, mask);
        }
    }
}

template <typename T> struct FpStreamKernels {
    using Element = T;
    using Fn = void (*)(size_t, size_t, const T *, const T *, const T *, size_t, T *, size_t, bool);
    static constexpr size_t DEPTH = FP_STREAM_DEPTH;
    static T term(const T *, size_t) { return 0; }
    template <size_t... D> static constexpr std::array<Fn, DEPTH> make(std::index_sequence<D...>) {
        return {fpStreamKernel<T, D + 1>...};
    }
    static constexpr auto table = make(std::make_index_sequence<DEPTH>{});
};

template <typename T> struct FpPackKernels {
    using Fn = void (*)(size_t, size_t, const T *, const T *, size_t, T *, size_t, bool, T *, size_t, size_t);
    static constexpr size_t DEPTH = FP_STREAM_DEPTH;
    template <size_t... D> static constexpr std::array<Fn, DEPTH> make(std::index_sequence<D...>) {
        return {fpPackKernel<T, D + 1>...};
    }
    static constexpr auto table = make(std::make_index_sequence<DEPTH>{});
};

template <typename T> struct IntStreamKernels {
    using Element = T;
    using Fn = void (*)(size_t, size_t, const T *, const T *, const T *, size_t, T *, size_t, bool);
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
    static thread_local StreamScratch scratch;
    static const size_t STRIP = explore("GEMM_STRIP", 384 << 10) / sizeof(T);

    const size_t M = i1 - i0, N = j1 - j0;
    const size_t ncMax = roundUp(divUp(N, divUp(M * N, STRIP)), W), groups = divUp(pr.K, DEPTH);
    // Compact, because rows a multiple of 4 KiB apart would share an L1 set, and
    // the kernel goes over all of them for every vector of B.
    T *a = scratch.a.template get<T>(M * pr.K), *terms = scratch.terms.template get<T>(M * groups);
    for (size_t g = 0, p0 = 0; g < groups; ++g) {
        const size_t depth = (pr.K - p0) / (groups - g);
        T *out = a + M * p0;
        for (size_t i = 0; i < M; ++i, out += depth) {
            for (size_t p = 0; p < depth; ++p)
                out[p] = *pr.a(i0 + i, p0 + p);
            terms[g * M + i] = Kernels::term(out, depth);
        }
        p0 += depth;
    }
    const size_t rowB = rowSkipFor<T>(ncMax);
    T *transposed = pr.transB ? scratch.b.template get<T>((DEPTH + W) * rowB) : nullptr;

    for (size_t jc = j0; jc < j1; jc += ncMax) {
        const size_t nc = std::min(ncMax, j1 - jc);
        for (size_t g = 0, p0 = 0; g < groups; ++g) {
            const size_t depth = (pr.K - p0) / (groups - g);
            const T *b = pr.b(p0, jc);
            size_t ldb = pr.ldb;
            if (pr.transB) {
                transposeInto(b, pr.ldb, depth, nc, transposed, rowB);
                b = transposed;
                ldb = rowB;
            }
            Kernels::table[depth - 1](M, nc, a + M * p0, terms + g * M, b, ldb, pr.c(i0, jc), pr.ldc, p0 != 0);
            p0 += depth;
        }
    }
}
