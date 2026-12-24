// Strassen's algorithm on top of the Winograd kernels, for integers modulo 2^32
// and 2^64. Included once per instruction set, inside its namespace and target
// region.
//
// It is exact here, as all arithmetic is modulo 2^n. Floats must not use it: it
// would break the error bound |C - AB| <= c K eps |A||B| per element.
//
// The additions are cheap where the data moves anyway: sums of B are formed while
// packing, sums of A row by row in L1 right before the kernel broadcasts them,
// and a row of tiles goes from L1 straight to all blocks of C that need it.

// One operand cut into a grid of equal blocks. The last blocks may reach past the
// matrix; what is missing counts as zero.
template <typename T> struct Grid {
    T *data;
    size_t skip, rows, columns, blockRows, blockColumns;

    // Row r of a block, and how many of its elements exist.
    T *row(const StrassenTerm &t, size_t r) const {
        return data + (t.row * blockRows + r) * skip + t.column * blockColumns;
    }
    size_t rowsLeft(const StrassenTerm &t, size_t from) const {
        const size_t start = t.row * blockRows + from;
        return start < rows ? std::min(rows - start, blockRows - from) : 0;
    }
    size_t width(const StrassenTerm &t) const {
        const size_t start = t.column * blockColumns;
        return start < columns ? std::min(columns - start, blockColumns) : 0;
    }
};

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

// Row r of every block in a sum, as one pointer per term.
template <typename T> struct SumRows {
    const T *terms[4], *ahead[4];

    // zeros must have a whole row of a block. Rows that end early are completed
    // in edge, which holds one per term.
    SumRows(const Grid<const T> &grid, const StrassenProduct::Sum &sum, size_t r, const T *zeros, T *edge) {
        for (size_t t = 0; t < sum.count; ++t, edge += grid.blockColumns) {
            const StrassenTerm &term = sum.terms[t];
            const size_t width = grid.width(term);
            terms[t] = ahead[t] = zeros;
            if (width == 0 || grid.rowsLeft(term, r) == 0)
                continue;
            terms[t] = grid.row(term, r);
            ahead[t] = terms[t] + PACK_AHEAD_ROWS * grid.skip;
            if (width < grid.blockColumns) {
                std::fill_n(std::copy_n(terms[t], width, edge), grid.blockColumns - width, T(0));
                terms[t] = edge;
            }
        }
    }

    // Moves on by some columns.
    void skip(size_t count, size_t columns) {
        for (size_t t = 0; t < count; ++t) {
            terms[t] += columns;
            ahead[t] += columns;
        }
    }
};

// One vector of a sum. The first term is always positive, and in a sum of four
// the signs multiply, because it stems from two levels: + SECOND THIRD
// SECOND * THIRD. So a sum of one, two or four terms has only 1, 2 or 4 patterns.
template <typename T, size_t COUNT, bool SECOND, bool THIRD, typename... Mask>
[[gnu::always_inline]] inline typename Simd<T>::V sumAt(const T *const *terms, size_t j, Mask... mask) {
    using S = Simd<T>;
    auto x = S::load(terms[0] + j, mask...);
    if constexpr (COUNT >= 2) {
        const auto y = S::load(terms[1] + j, mask...);
        x = SECOND ? S::sub(x, y) : S::add(x, y);
    }
    if constexpr (COUNT == 4) {
        const auto y = S::load(terms[2] + j, mask...), z = S::load(terms[3] + j, mask...);
        x = THIRD ? S::sub(x, y) : S::add(x, y);
        x = SECOND != THIRD ? S::sub(x, z) : S::add(x, z);
    }
    return x;
}

// Writes n elements of a sum in runs of runLength, stride elements apart: the
// panels of B, or a single run for a row of A. Writes whole vectors, but reads
// nothing past n, where the caller's matrix may end.
template <typename T, size_t COUNT, bool SECOND, bool THIRD>
void writeSumAs(const SumRows<T> &rows, size_t n, size_t runLength, size_t stride, T *dst) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    for (size_t j = 0; j < n; j += runLength, dst += stride)
        for (size_t x = j; x < std::min(n, j + runLength); x += W) {
            for (size_t t = 0; t < COUNT; ++t)
                _mm_prefetch(reinterpret_cast<const char *>(rows.ahead[t] + x), _MM_HINT_T0);
            if (x + W <= n)
                S::store(dst + (x - j), sumAt<T, COUNT, SECOND, THIRD>(rows.terms, x));
            else
                S::store(dst + (x - j), sumAt<T, COUNT, SECOND, THIRD>(rows.terms, x, S::firstLanes(n - x)));
        }
}

template <typename T> using WriteSum = void (*)(const SumRows<T> &, size_t, size_t, size_t, T *);

template <typename T> WriteSum<T> chooseWriteSum(const StrassenProduct::Sum &sum) {
    if (sum.count == 1)
        return writeSumAs<T, 1, false, false>;
    const bool second = sum.terms[1].minus;
    if (sum.count == 2)
        return second ? writeSumAs<T, 2, true, false> : writeSumAs<T, 2, false, false>;
    if (sum.terms[2].minus)
        return second ? writeSumAs<T, 4, true, true> : writeSumAs<T, 4, false, true>;
    return second ? writeSumAs<T, 4, true, false> : writeSumAs<T, 4, false, false>;
}

struct StrassenScratch {
    Scratch a, b, c, terms, edges;
    LineQueue ahead;
};

// C = A * B, or += if add is set, for operands stored by rows. The table belongs
// to a side x side grid of blocks.
template <typename T, size_t COUNT>
void strassen(size_t M, size_t N, size_t K, const T *A, size_t lda, const T *B, size_t ldb, T *C, size_t ldc, bool add,
              const std::array<StrassenProduct, COUNT> &products, size_t side) {
    using S = Simd<T>;
    using Kernels = WinogradKernels<T>;
    constexpr size_t W = S::W, MR = Kernels::MR, NV = Kernels::NV, NR = NV * W;
    static thread_local StrassenScratch scratch;
    static const size_t L2 = explore("GEMM_SL2", 576 << 10) / sizeof(T);

    const size_t m = divUp(M, side), n = roundUp(divUp(N, side), W), k = roundUp(divUp(K, side), 2);
    const Grid<const T> a{A, lda, M, K, m, k}, b{B, ldb, K, N, k, n};
    const Grid<T> c{C, ldc, M, N, m, n};
    // The packed sum of B has to stay in L2, so a wide block is computed in
    // strips.
    const size_t strip = std::min(n, roundUp(divUp(n, divUp(n * k, L2)), NR));

    const size_t rowA = rowSkipFor<T>(k), rowC = rowSkipFor<T>(strip), rowPanels = divUp(m, MR);
    T *sumA = scratch.a.template get<T>(MR * rowA), *sumB = scratch.b.template get<T>(k * strip);
    T *result = scratch.c.template get<T>(MR * rowC);
    const size_t longest = std::max(rowA, rowSkipFor<T>(n));
    T *zeros = scratch.edges.template get<T>(5 * longest), *edge = zeros + longest;
    std::fill_n(zeros, longest, T(0));
    T *columnTerms = scratch.terms.template get<T>(strip + NR + m), *rowTerms = columnTerms + strip + NR;
    bool written[4][4] = {};

    for (const StrassenProduct &product : products) {
        const WriteSum<T> writeA = chooseWriteSum<T>(product.a), writeB = chooseWriteSum<T>(product.b);
        for (size_t left = 0; left < n; left += strip) {
            const size_t width = std::min(strip, n - left), whole = width / NR * NR, rest = width - whole;
            for (size_t p = 0; p < k; ++p) {
                SumRows<T> rows(b, product.b, p, zeros, edge);
                rows.skip(product.b.count, left);
                writeB(rows, whole, NR, NR * k, sumB + p * NR);
                if (rest) {
                    rows.skip(product.b.count, whole);
                    writeB(rows, rest, rest, 0, sumB + whole * k + p * rest);
                }
            }
            for (size_t j = 0; j < width; j += NR)
                panelTerms(sumB + j * k, k, std::min(NV, (width - j) / W), columnTerms + j);

            for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                const size_t mr = (m - i) / (rowPanels - r);
                for (size_t x = 0; x < mr; ++x) {
                    writeA(SumRows<T>(a, product.a, i + x, zeros, edge), k, k, 0, sumA + x * rowA);
                    if (left == 0)
                        rowTerms[i + x] = rowTerm(sumA + x * rowA, k);
                }
                LineQueue &ahead = scratch.ahead;
                ahead.restart(4 * MR * ((k + width) * sizeof(T) / CACHE_LINE + 2), k);
                const size_t next = i + mr;
                if (next < m) {
                    for (size_t t = 0; t < product.a.count; ++t)
                        ahead.addRows(a.row(product.a.terms[t], next), lda * sizeof(T),
                                      std::min(MR, a.rowsLeft(product.a.terms[t], next)), k * sizeof(T));
                    for (size_t t = 0; t < product.c.count; ++t)
                        ahead.addRows(c.row(product.c.terms[t], next) + left, ldc * sizeof(T),
                                      std::min(MR, c.rowsLeft(product.c.terms[t], next)), width * sizeof(T));
                }
                ahead.finish(sumA, k);
                for (size_t j = 0; j < width; j += NR) {
                    const size_t vectors = std::min(NV, (width - j) / W);
                    Kernels::table[vectors - 1][mr - 1](k, sumA, rowA, sumB + j * k, rowTerms + i, columnTerms + j,
                                                        result + j, rowC, S::firstLanes(W), false, ahead.take(k));
                }
                for (size_t t = 0; t < product.c.count; ++t) {
                    const StrassenTerm &term = product.c.terms[t];
                    const size_t rows = std::min(mr, c.rowsLeft(term, i)), wide = c.width(term);
                    if (wide > left)
                        for (size_t x = 0; x < rows; ++x)
                            moveRow(c.row(term, i + x) + left, result + x * rowC, std::min(width, wide - left),
                                    term.minus, add || written[term.row][term.column]);
                }
                i += mr;
            }
        }
        for (size_t t = 0; t < product.c.count; ++t)
            written[product.c.terms[t].row][product.c.terms[t].column] = true;
    }
}

struct StrassenCopies {
    Scratch a, b;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread, with
// Strassen's algorithm if the tile is large enough for it.
template <typename T> void integerTile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    static thread_local StrassenCopies copies;
    static const size_t LEVELS = explore("GEMM_LEVELS", 2), LEAF = explore("GEMM_LEAF", 320),
                        SMALLEST = explore("GEMM_SMALLEST", 224);
    constexpr size_t W = Simd<T>::W;

    const size_t M = i1 - i0, N = j1 - j0, least = std::min({M, N, pr.K});
    const size_t levels = std::min<size_t>(LEVELS, least >= 4 * SMALLEST ? 2 : least >= 2 * SMALLEST ? 1 : 0);
    if (levels == 0)
        return winogradTile(pr, i0, i1, j0, j1);

    // Equal chunks, each cut into side x side x side blocks of about LEAF.
    const size_t side = size_t(1) << levels, largest = side * LEAF * 5 / 4;
    const size_t mcMax = divUp(M, divUp(M, largest)), ncMax = roundUp(divUp(N, divUp(N, largest)), W);
    const size_t kcMax = divUp(pr.K, divUp(pr.K, largest));
    for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
        const size_t kc = std::min(kcMax, pr.K - p0);
        for (size_t ic = i0; ic < i1; ic += mcMax) {
            const size_t mc = std::min(mcMax, i1 - ic);
            const T *a = pr.a(ic, p0);
            size_t lda = pr.lda;
            if (pr.transA) {
                lda = rowSkipFor<T>(kc);
                T *rows = copies.a.template get<T>((mc + W) * lda);
                transposeInto(a, pr.lda, mc, kc, rows, lda);
                a = rows;
            }
            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc);
                const T *b = pr.b(p0, jc);
                size_t ldb = pr.ldb;
                if (pr.transB) {
                    ldb = rowSkipFor<T>(nc);
                    T *rows = copies.b.template get<T>((kc + W) * ldb);
                    transposeInto(b, pr.ldb, kc, nc, rows, ldb);
                    b = rows;
                }
                if (levels == 2)
                    strassen(mc, nc, kc, a, lda, b, ldb, pr.c(ic, jc), pr.ldc, p0 != 0, STRASSEN_49, side);
                else
                    strassen(mc, nc, kc, a, lda, b, ldb, pr.c(ic, jc), pr.ldc, p0 != 0, STRASSEN_7, side);
            }
        }
    }
}
