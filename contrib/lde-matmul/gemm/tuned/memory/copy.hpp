// Copying operands for 4- and 8-byte elements. Included once per instruction set,
// inside its namespace and target region.

template <size_t N> using Constant = std::integral_constant<size_t, N>;

// Calls f with n as a constant, for 1 <= n <= MOST.
template <size_t MOST, size_t N = 1, class F> [[gnu::always_inline]] inline void withConstant(size_t n, const F &f) {
    if (n == N)
        f(Constant<N>{});
    else if constexpr (N < MOST)
        withConstant<MOST, N + 1>(n, f);
}

// Packs kc x nc of op(B) into panels of nv vectors, each with one row per inner
// index. The last panel may have fewer vectors; missing columns become zero.
template <typename T>
void packBlock(const Problem<T> &pr, size_t p0, size_t kc, size_t jc, size_t nc, size_t nv, T *dst) {
    using S = Simd<T>;
    using L = Lanes<sizeof(T)>;
    constexpr size_t W = S::W;
    const size_t NR = nv * W, padded = roundUp(nc, W);
    if (!pr.transB) {
        // Along the rows of B, whatever the panels want: out of L3 or memory
        // that is twice as fast as panel by panel, which visits a new page for
        // every few cache lines. The hardware prefetcher stops at the end of
        // each short row, so the rows to come are fetched by hand.
        const auto last = S::firstLanes(nc - (padded - W));
        for (size_t p = 0; p < kc; ++p) {
            const T *row = pr.b(p0 + p, jc), *ahead = pr.b(p0 + p + PACK_AHEAD_ROWS, jc);
            for (size_t j = 0; j < padded; j += NR) {
                const size_t vectors = std::min(nv, (padded - j) / W);
                T *out = dst + j * kc + p * vectors * W;
                for (size_t v = 0; v < vectors; ++v) {
                    const size_t x = j + v * W;
                    _mm_prefetch(reinterpret_cast<const char *>(ahead + x), _MM_HINT_T0);
                    S::store(out + v * W, x + W < padded ? S::load(row + x) : S::load(row + x, last));
                }
            }
        }
        return;
    }
    // One vector of columns after the other: those are W rows of the stored matrix.
    // A whole panel at once would be more streams than the hardware prefetcher
    // follows. It still needs some help.
    constexpr size_t AHEAD = 256 / sizeof(T);
    for (size_t j = 0; j < padded; j += NR) {
        const size_t vectors = std::min(nv, (padded - j) / W), step = vectors * W;
        for (size_t v = 0; v < vectors; ++v) {
            const size_t x = j + v * W, cols = std::min(W, nc - x);
            for (size_t p = 0; p < kc; p += W) {
                const size_t depth = std::min(W, kc - p);
                const auto depthMask = S::firstLanes(depth);
                typename L::V r[W];
                for (size_t c = 0; c < W; ++c) {
                    if (c < cols)
                        _mm_prefetch(reinterpret_cast<const char *>(pr.b(p0 + p + AHEAD, jc + x + c)), _MM_HINT_T0);
                    r[c] = c < cols ? L::load(pr.b(p0 + p, jc + x + c), depthMask) : L::zero();
                }
                transposeTile(r);
                for (size_t q = 0; q < depth; ++q)
                    L::store(dst + j * kc + (p + q) * step + v * W, r[q]);
            }
        }
    }
}

// Copies rows x cols of a matrix that is stored the other way round. Goes along
// the rows of the source, which the hardware prefetcher follows. Writes whole
// vectors: up to W elements past the last row and column.
template <typename T>
void transposeInto(const T *src, size_t stride, size_t rows, size_t cols, T *dst, size_t dstStride) {
    using L = Lanes<sizeof(T)>;
    constexpr size_t W = Simd<T>::W, AHEAD = 512 / sizeof(T);
    // Every store goes to another row, which no hardware prefetcher follows. If the copy does not
    // stay in L2, fetching its lines first saves a third of the time.
    const bool far = rows * dstStride * sizeof(T) > 4 << 20;
    // The hardware prefetcher needs a start in every row. Of a short piece, the same columns of the
    // next rows are fetched. Further along the row there are only those of the next thread.
    const size_t ahead = rows * sizeof(T) <= 2048 ? W * stride : AHEAD;
    for (size_t j = 0; j < cols; j += W) {
        const size_t width = std::min(W, cols - j);
        for (size_t i = 0; i < rows; i += W) {
            const size_t height = std::min(W, rows - i);
            const auto mask = Simd<T>::firstLanes(height);
            typename L::V r[W];
            for (size_t x = 0; x < W; ++x) {
                if (x < width)
                    _mm_prefetch(reinterpret_cast<const char *>(src + (j + x) * stride + i + ahead), _MM_HINT_T0);
                r[x] = x < width ? L::load(src + (j + x) * stride + i, mask) : L::zero();
            }
            if (far)
                for (size_t x = 0; x < height; ++x)
                    prefetchWrite(dst + (i + x) * dstStride + j + W);
            transposeTile(r);
            for (size_t x = 0; x < height; ++x)
                L::store(dst + (i + x) * dstStride + j, r[x]);
        }
    }
}

// Copies rows x cols, up to W elements past the end of each row.
template <typename T> void copyRows(const T *src, size_t stride, size_t rows, size_t cols, T *dst, size_t dstStride) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    const size_t whole = (cols - 1) / W * W;
    const auto last = S::firstLanes(cols - whole);
    for (size_t i = 0; i < rows; ++i, src += stride, dst += dstStride) {
        for (size_t j = 0; j < whole; j += W) {
            _mm_prefetch(reinterpret_cast<const char *>(src + 2 * stride + j), _MM_HINT_T0);
            S::store(dst + j, S::load(src + j));
        }
        S::store(dst + whole, S::load(src + whole, last));
    }
}

// Copies the transpose of rows x cols of src to dst, and writes nothing else there.
template <typename T>
void transposeExactly(const T *src, size_t srcSkip, size_t rows, size_t cols, T *dst, size_t dstSkip) {
    using L = Lanes<sizeof(T)>;
    constexpr size_t W = Simd<T>::W;
    // The core hides the latency of L2 by itself, but not more.
    const bool far = rows * cols * sizeof(T) > 512 << 10;
    for (size_t j = 0; j < cols; j += W) {
        const size_t width = std::min(W, cols - j);
        const auto across = Simd<T>::firstLanes(width);
        // From the second step on, this writes whole cache lines. Split ones take up to
        // twice as long: a line that is still needed for its other half may have left L1.
        const size_t toLine = -reinterpret_cast<uintptr_t>(dst + j * dstSkip) % CACHE_LINE / sizeof(T) % W;
        for (size_t i = 0, height; i < rows; i += height) {
            height = std::min(i == 0 && toLine ? toLine : W, rows - i);
            const auto down = Simd<T>::firstLanes(height);
            if (far)
                for (size_t x = 0; x < W; ++x) {
                    _mm_prefetch(reinterpret_cast<const char *>(src + (i + W + x) * srcSkip + j), _MM_HINT_T0);
                    if (x < width)
                        prefetchWrite(dst + (j + x) * dstSkip + i + W);
                }
            typename L::V r[W];
            for (size_t x = 0; x < W; ++x)
                r[x] = x < height ? L::load(src + (i + x) * srcSkip + j, across) : L::zero();
            transposeTile(r);
            for (size_t x = 0; x < width; ++x)
                L::store(dst + (j + x) * dstSkip + i, r[x], down);
        }
    }
}

// dst = src, or +=, with src negated if MINUS.
template <typename T, bool MINUS, bool ADD> void moveRowAs(T *dst, const T *src, size_t n) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    size_t j = 0;
    for (; j + W <= n; j += W) {
        const auto x = S::load(src + j), y = ADD ? S::load(dst + j) : S::zero();
        S::store(dst + j, MINUS ? S::sub(y, x) : S::add(y, x));
    }
    if (j < n) {
        const auto mask = S::firstLanes(n - j);
        const auto x = S::load(src + j, mask), y = ADD ? S::load(dst + j, mask) : S::zero();
        S::store(dst + j, MINUS ? S::sub(y, x) : S::add(y, x), mask);
    }
}

template <typename T> void moveRow(T *dst, const T *src, size_t n, bool minus, bool add) {
    if (add)
        minus ? moveRowAs<T, true, true>(dst, src, n) : moveRowAs<T, false, true>(dst, src, n);
    else
        minus ? moveRowAs<T, true, false>(dst, src, n) : moveRowAs<T, false, false>(dst, src, n);
}
