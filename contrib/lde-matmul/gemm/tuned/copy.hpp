// Copying operands for 4- and 8-byte elements. Included once per instruction set,
// inside its namespace and target region.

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
    for (size_t j = 0; j < padded; j += NR) {
        const size_t vectors = std::min(nv, (padded - j) / W), step = vectors * W;
        for (size_t p = 0; p < kc; p += W) {
            const size_t depth = std::min(W, kc - p);
            const auto depthMask = S::firstLanes(depth);
            for (size_t v = 0; v < vectors; ++v) {
                const size_t x = j + v * W, cols = std::min(W, nc - x);
                typename L::V r[W];
                for (size_t c = 0; c < W; ++c)
                    r[c] = c < cols ? L::load(pr.b(p0 + p, jc + x + c), depthMask) : L::zero();
                transposeTile(r);
                for (size_t q = 0; q < depth; ++q)
                    L::store(dst + j * kc + (p + q) * step + v * W, r[q]);
            }
        }
    }
}

// The cache lines of a block of a matrix, as offsets from its first element. A
// kernel can walk through them with one load per line and no arithmetic, which
// would take ports away from the multiplications.
struct LineList {
    const char *base = nullptr;
    const uint32_t *next = nullptr, *end = nullptr;
};

// Lists the lines along the rows, the order memory delivers fastest. May be read
// up to slack entries past the end.
inline LineList listLines(size_t rows, size_t rowBytes, size_t strideBytes, Scratch &scratch, size_t slack) {
    if (rows * strideBytes > UINT32_MAX)
        return {};
    // One more than fits: the first element rarely starts a line.
    const size_t perRow = rowBytes / CACHE_LINE + 1;
    uint32_t *list = scratch.get<uint32_t>(rows * perRow + slack), *out = list;
    for (size_t r = 0; r < rows; ++r)
        for (size_t l = 0; l < perRow; l += explore("GEMM_TOUCH", 1))
            *out++ = static_cast<uint32_t>(r * strideBytes + l * CACHE_LINE);
    std::fill_n(out, slack, 0);
    return {nullptr, list, out};
}

// A row skip for cols elements that keeps rows from sharing an L1 set: whole
// cache lines, and an odd number of them.
template <typename T> constexpr size_t rowSkipFor(size_t cols) {
    const size_t line = CACHE_LINE / sizeof(T), lines = divUp(cols, line);
    return (lines | 1) * line;
}

// Copies rows x cols of a matrix that is stored the other way round. Goes along
// the rows of the source, which the hardware prefetcher follows. Writes whole
// vectors: up to W elements past the last row and column.
template <typename T>
void transposeInto(const T *src, size_t stride, size_t rows, size_t cols, T *dst, size_t dstStride) {
    using L = Lanes<sizeof(T)>;
    constexpr size_t W = Simd<T>::W;
    for (size_t j = 0; j < cols; j += W) {
        const size_t width = std::min(W, cols - j);
        for (size_t i = 0; i < rows; i += W) {
            const size_t height = std::min(W, rows - i);
            const auto mask = Simd<T>::firstLanes(height);
            typename L::V r[W];
            for (size_t x = 0; x < W; ++x)
                r[x] = x < width ? L::load(src + (j + x) * stride + i, mask) : L::zero();
            transposeTile(r);
            for (size_t x = 0; x < height; ++x)
                L::store(dst + (i + x) * dstStride + j, r[x]);
        }
    }
}
