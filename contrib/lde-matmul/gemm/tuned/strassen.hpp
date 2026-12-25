// Strassen's algorithm for integers modulo 2^8, 2^32 and 2^64. Included once per instruction
// set, inside its namespace and target region.
//
// It is exact here, as all arithmetic is modulo 2^n. Floats must not use it: it would break
// the error bound |C - AB| <= c K eps |A||B| per element.
//
// The matrices are cut into 2 x 2 or 4 x 4 blocks, and 7 or 49 products of sums of blocks
// replace 8 or 64 of blocks. The additions are cheap where the data moves anyway: sums of B
// are formed while packing, sums of A in L1 or L2 right before the kernel reads them.
//
// Threads divide each of the products like an ordinary one. A thread has the same rows and
// columns of all blocks of C, so nobody has to wait for others between two products.

// The size of the blocks: m x k, k x n and m x n. The last ones may reach past the end of the
// matrices, where everything counts as zero.
struct StrassenCut {
    size_t levels = 0, m = 0, n = 0, k = 0;
};

// The blocks of one sum, the row skips of which may differ. The first term is always positive,
// and in a sum of four the signs multiply, because it stems from two levels: + SECOND THIRD
// SECOND * THIRD. So a sum of one, two or four terms has only 1, 2 or 4 patterns.
template <typename T> struct SumTerms {
    const T *first[4];
    size_t skip[4];
};

// Forms rows x columns of a sum, from this column on. In every row, runs of runLength elements
// go to places runStep apart: the panels of B, or a single run for A. Writes whole vectors, but
// reads nothing past the block.
template <typename T, size_t COUNT, bool SECOND, bool THIRD>
void formSumAs(const SumTerms<T> &terms, size_t column, size_t rows, size_t columns, size_t runLength, size_t runStep,
               T *dst, size_t dstSkip) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    const auto last = S::firstLanes(columns - (divUp(columns, W) - 1) * W);
    const T *x[4], *ahead[4];
    for (size_t t = 0; t < COUNT; ++t) {
        x[t] = terms.first[t] + column;
        ahead[t] = x[t] + terms.skip[t]; // one row is enough, more is slower
    }
    const auto at = [&](size_t j, auto... mask) __attribute__((always_inline, target(TARGET_ISA))) {
        auto sum = S::load(x[0] + j, mask...);
        if constexpr (COUNT >= 2) {
            const auto y = S::load(x[1] + j, mask...);
            sum = SECOND ? S::sub(sum, y) : S::add(sum, y);
        }
        if constexpr (COUNT == 4) {
            const auto y = S::load(x[2] + j, mask...), z = S::load(x[3] + j, mask...);
            sum = THIRD ? S::sub(sum, y) : S::add(sum, y);
            sum = SECOND != THIRD ? S::sub(sum, z) : S::add(sum, z);
        }
        return sum;
    };
    for (size_t i = 0; i < rows; ++i, dst += dstSkip) {
        T *run = dst;
        for (size_t j = 0; j < columns; j += runLength, run += runStep)
            for (size_t c = j; c < std::min(columns, j + runLength); c += W) {
#pragma GCC unroll 4
                for (size_t t = 0; t < COUNT; ++t)
                    _mm_prefetch(reinterpret_cast<const char *>(ahead[t] + c), _MM_HINT_T0);
                S::store(run + (c - j), c + W < columns ? at(c) : at(c, last));
            }
#pragma GCC unroll 4
        for (size_t t = 0; t < COUNT; ++t) {
            x[t] += terms.skip[t];
            ahead[t] += terms.skip[t];
        }
    }
}

template <typename T>
using FormSum = void (*)(const SumTerms<T> &, size_t, size_t, size_t, size_t, size_t, T *, size_t);

template <typename T> FormSum<T> chooseFormSum(const StrassenProduct::Sum &sum) {
    if (sum.count == 1)
        return formSumAs<T, 1, false, false>;
    const bool second = sum.terms[1].minus;
    if (sum.count == 2)
        return second ? formSumAs<T, 2, true, false> : formSumAs<T, 2, false, false>;
    if (sum.terms[2].minus)
        return second ? formSumAs<T, 4, true, true> : formSumAs<T, 4, false, true>;
    return second ? formSumAs<T, 4, true, false> : formSumAs<T, 4, false, false>;
}

// What depends on the type: how a sum of blocks of B is packed, what has to be known about the
// rows of a sum of blocks of A, and the kernel. This one is for 4 and 8 bytes.
template <typename T> class StrassenKernel {
    using S = Simd<T>;
    using Kernels = WinogradKernels<T>;
    static constexpr size_t W = S::W;

    Scratch packed, terms;
    T *b = nullptr, *columnTerms = nullptr, *rowTerms = nullptr;
    size_t kc = 0, width = 0, whole = 0, rest = 0;

  public:
    static constexpr size_t MR = Kernels::MR, NR = Kernels::NR;
    // Blocks consist of whole vectors of columns and pairs of inner indices.
    static constexpr size_t COLUMN_UNIT = W, DEPTH_UNIT = 2;
    // For so many rows, the sums of A are formed at once.
    static constexpr size_t ROWS = MR;
    // Threads exchange multiples of so many rows.
    static constexpr size_t CHUNK_UNIT = 12;

    // Copies an operand that is stored the other way round. Writes up to a vector past the
    // last row and column.
    static void transpose(const T *src, size_t stride, size_t rows, size_t columns, T *dst, size_t skip) {
        transposeInto(src, stride, rows, columns, dst, skip);
    }

    // How many lines the kernel fetches per tile.
    static size_t linesPerTile(size_t depth) { return depth; }

    void begin(size_t mostDepth, size_t mostColumns) {
        b = packed.template get<T>(mostDepth * roundUp(mostColumns, W));
        columnTerms = terms.template get<T>(roundUp(mostColumns, W) + ROWS);
        rowTerms = columnTerms + roundUp(mostColumns, W);
    }
    // A block of B of this size. All its rows come next, in any order.
    void startBlock(size_t depth, size_t columns) {
        kc = depth;
        width = columns;
        whole = width / NR * NR;
        rest = roundUp(width - whole, W);
    }
    // Rows p to p + count, and columns from left on, which is a multiple of NR. The sum starts
    // there, too.
    void packRows(FormSum<T> form, const SumTerms<T> &sum, size_t p, size_t count, size_t left, size_t right) {
        if (left < whole)
            form(sum, 0, count, std::min(right, whole) - left, NR, NR * kc, b + left * kc + p * NR, NR);
        if (right > whole)
            form(sum, whole - std::min(left, whole), count, right - whole, rest, 0, b + whole * kc + p * rest, rest);
    }
    void finishBlock() {
        // Once per column.
        for (size_t j = 0; j < width; j += NR)
            panelTerms(b + j * kc, kc, std::min(Kernels::NV, divUp(width - j, W)), columnTerms + j);
    }
    void prepareRows(const T *a, size_t skip, size_t rows) {
        for (size_t i = 0; i < rows; ++i)
            rowTerms[i] = rowTerm(a + i * skip, kc);
    }
    // Computes mr of the prepared rows for all columns of the block. Writes whole vectors.
    void rowOfTiles(const T *a, size_t skip, size_t row, size_t mr, T *c, size_t ldc, bool add,
                    LineQueue &ahead) const {
        for (size_t j = 0; j < width; j += NR) {
            const size_t vectors = std::min(Kernels::NV, divUp(width - j, W));
            Kernels::table[vectors - 1][mr - 1](kc, a + row * skip, skip, b + j * kc, rowTerms + row, columnTerms + j,
                                                c + j, ldc, S::firstLanes(W), add, ahead.take(kc));
        }
    }
};

// How the threads of a team go through a product of two blocks. A thread packs so many inner
// indices and columns of B at a time.
template <typename T> struct StrassenBlocking {
    size_t kc, strip;
    // For the rows of a strip in memory.
    size_t skip;

    StrassenBlocking(size_t N, size_t K) {
        using Kernel = StrassenKernel<T>;
        static const size_t L2 = explore("GEMM_SL2", 688 << 10) / sizeof(T);
        static const size_t KC = explore("GEMM_SKC", sizeof(T) == 1 ? 1000 : 300),
                            KC1 = explore("GEMM_SKC1", sizeof(T) == 1 ? 1000 : 400);
        kc = K <= KC1 ? K : roundUp(evenPart(K, KC), Kernel::DEPTH_UNIT);
        const size_t most = std::max(L2 / kc / Kernel::NR * Kernel::NR, Kernel::NR);
        strip = N <= most ? N : std::min(N, roundUp(evenPart(N, most), Kernel::NR));
        skip = rowSkipFor<T>(strip);
    }
    size_t steps(size_t N, size_t K) const { return divUp(N, strip) * divUp(K, kc); }
};

// Rows and columns of an operand, cut into blocks of a size.
template <typename T> struct BlockedOperand {
    const T *first;
    size_t skip, rows, columns, blockRows, blockColumns;

    // Points sum to rows x columns of its blocks, starting at (row, column) of each. Where the
    // matrix ends in there, copies take their place, completed with zeros.
    void select(const StrassenProduct::Sum &blocks, size_t row, size_t column, size_t rowCount, size_t columnCount,
                T *copies, SumTerms<T> &sum) const {
        for (size_t t = 0; t < blocks.count; ++t) {
            const size_t top = blocks.terms[t].row * blockRows + row,
                         left = blocks.terms[t].column * blockColumns + column;
            sum.first[t] = first + top * skip + left;
            sum.skip[t] = skip;
            if (top + rowCount <= rows && left + columnCount <= columns)
                continue;
            const size_t height = left < columns && top < rows ? std::min(rowCount, rows - top) : 0;
            const size_t copySkip = rowSkipFor<T>(columnCount);
            T *copy = copies + t * rowCount * copySkip;
            std::fill_n(copy, rowCount * copySkip, T(0));
            if (height)
                copyRows(sum.first[t], skip, height, std::min(columnCount, columns - left), copy, copySkip);
            sum.first[t] = copy;
            sum.skip[t] = copySkip;
        }
    }

    // How many of these columns, a multiple of unit, all blocks of a sum have.
    size_t complete(const StrassenProduct::Sum &blocks, size_t column, size_t columnCount, size_t unit) const {
        size_t least = columnCount;
        for (size_t t = 0; t < blocks.count; ++t) {
            const size_t left = blocks.terms[t].column * blockColumns + column;
            if (left + columnCount > columns)
                least = std::min(least, left < columns ? (columns - left) / unit * unit : 0);
        }
        return least;
    }
};

template <typename T> struct StrassenScratch {
    StrassenKernel<T> kernel;
    Scratch rowsOfA, result, copies;
    LineQueue ahead;
};

// Computes columns [j0, j1) of every block of C, for the rows that share gives the calling
// thread. Adds to C if add is set. The team adds up a product in sums, which has room for a
// strip and all rows of a block, and moves it to the blocks of C at the end. So C is loaded and
// stored twice per product at most, however deep the blocks are.
template <typename T, size_t COUNT>
void strassen(const Problem<T> &pr, const StrassenCut &cut, const std::array<StrassenProduct, COUNT> &products,
              RowShare &share, size_t j0, size_t j1, T *sums, bool add) {
    using Kernel = StrassenKernel<T>;
    constexpr size_t MR = Kernel::MR, ROWS = Kernel::ROWS, ROWS_OF_B = 16;
    static constinit thread_local StrassenScratch<T> scratch;
    const size_t m = cut.m, n = cut.n, k = cut.k;
    const StrassenBlocking<T> blocking(j1 - j0, k);
    const BlockedOperand<T> A{pr.A, pr.lda, pr.M, pr.K, m, k}, B{pr.B, pr.ldb, pr.K, pr.N, k, n};
    const size_t kcMax = blocking.kc, strip = blocking.strip;
    // A product that is over after one block of B goes from L1 to C.
    const bool direct = kcMax >= k;

    Kernel &kernel = scratch.kernel;
    kernel.begin(kcMax, strip);
    const size_t skipA = rowSkipFor<T>(kcMax);
    T *rowsOfA = scratch.rowsOfA.template get<T>(ROWS * skipA),
      *result = scratch.result.template get<T>(MR * blocking.skip);
    T *copies = scratch.copies.template get<T>(4 * std::max(ROWS * skipA, ROWS_OF_B * blocking.skip));
    LineQueue &ahead = scratch.ahead;
    ahead.begin(SIZE_MAX, rowsOfA, kernel.linesPerTile(kcMax));
    share.plan<T>(share.mostRows(), COUNT * blocking.steps(j1 - j0, k), kcMax * strip, Kernel::CHUNK_UNIT);

    // Whether an earlier product has stored something there.
    bool written[4][4] = {};
    size_t step = 0;
    for (const StrassenProduct &product : products) {
        const FormSum<T> formA = chooseFormSum<T>(product.a), formB = chooseFormSum<T>(product.b);
        for (size_t left = j0; left < j1; left += strip)
            for (size_t p0 = 0; p0 < k; p0 += kcMax, ++step) {
                if (!share.worthPacking(step))
                    continue;
                const size_t width = std::min(strip, j1 - left), kc = std::min(kcMax, k - p0);
                const size_t lines = kernel.linesPerTile(kc);
                const bool last = p0 + kc == k;
                bool packed = false;
                while (const Rows rows = share.take(step)) {
                    if (!packed) {
                        kernel.startBlock(kc, width);
                        // Every thread of a team starts somewhere else, and finds what the
                        // others have loaded in the caches of its socket.
                        const size_t groups = divUp(kc, ROWS_OF_B), first = share.startOf(groups, 1);
                        const size_t complete = B.complete(product.b, left, width, Kernel::NR);
                        for (size_t g = 0; g < groups; ++g) {
                            const size_t p = (first + g) % groups * ROWS_OF_B, count = std::min(ROWS_OF_B, kc - p);
                            SumTerms<T> sum;
                            for (size_t from = 0, to = complete ? complete : width;; from = to, to = width) {
                                B.select(product.b, p0 + p, left + from, count, to - from, copies, sum);
                                kernel.packRows(formB, sum, p, count, from, to);
                                if (to == width)
                                    break;
                            }
                        }
                        kernel.finishBlock();
                        packed = true;
                    }
                    const size_t complete = A.complete(product.a, p0, kc, Simd<T>::W);
                    const CutWithEvenEnd groups(rows.count(), ROWS);
                    for (size_t top = rows.begin, g = 0, height; top < rows.end; top += height, ++g) {
                        height = groups[g];
                        SumTerms<T> sum;
                        for (size_t from = 0, to = complete ? complete : kc;; from = to, to = kc) {
                            A.select(product.a, top, p0 + from, height, to - from, copies, sum);
                            formA(sum, 0, height, to - from, to - from, 0, rowsOfA + from, skipA);
                            if (to == kc)
                                break;
                        }
                        kernel.prepareRows(rowsOfA, skipA, height);

                        const EvenCut tiles(height, divUp(height, MR));
                        for (size_t i = 0, r = 0, mr; i < height; i += mr, ++r) {
                            mr = tiles[r];
                            // What comes next: rows of A one group further, and sums and rows of
                            // C one tile further.
                            ahead.restart(9 * MR * ((kc + width) * sizeof(T) / CACHE_LINE + 2), lines);
                            const size_t nextOfA = top + height + i, next = top + i + mr;
                            for (size_t t = 0; nextOfA < m && t < product.a.count; ++t) {
                                const StrassenTerm &term = product.a.terms[t];
                                const size_t row = term.row * m + nextOfA, column = term.column * k + p0;
                                if (row < pr.M && column < pr.K)
                                    ahead.addRows(pr.A + row * pr.lda + column, pr.lda * sizeof(T),
                                                  std::min({mr, m - nextOfA, pr.M - row}), kc * sizeof(T));
                            }
                            if (!direct && next < m)
                                ahead.addRows(sums + next * blocking.skip, blocking.skip * sizeof(T),
                                              std::min(MR, m - next), width * sizeof(T));
                            for (size_t t = 0; last && next < m && t < product.c.count; ++t) {
                                const StrassenTerm &term = product.c.terms[t];
                                const size_t row = term.row * m + next, column = term.column * n + left;
                                if (row < pr.M && column < pr.N)
                                    ahead.addRows(pr.C + row * pr.ldc + column, pr.ldc * sizeof(T),
                                                  std::min({MR, m - next, pr.M - row}), width * sizeof(T));
                            }
                            ahead.finish(lines);

                            T *to = direct ? result : sums + (top + i) * blocking.skip;
                            kernel.rowOfTiles(rowsOfA, skipA, i, mr, to, blocking.skip, p0 != 0, ahead);
                            for (size_t t = 0; last && t < product.c.count; ++t) {
                                const StrassenTerm &term = product.c.terms[t];
                                const size_t row = term.row * m + top + i, column = term.column * n + left;
                                if (row >= pr.M || column >= pr.N)
                                    continue;
                                for (size_t x = 0; x < std::min(mr, pr.M - row); ++x)
                                    moveRow(pr.C + (row + x) * pr.ldc + column, to + x * blocking.skip,
                                            std::min(width, pr.N - column), term.minus,
                                            add || written[term.row][term.column]);
                            }
                        }
                    }
                    share.finish(rows);
                }
            }
        for (size_t t = 0; t < product.c.count; ++t)
            written[product.c.terms[t].row][product.c.terms[t].column] = true;
    }
}

template <typename T>
void strassen(const Problem<T> &pr, const StrassenCut &cut, RowShare &share, size_t j0, size_t j1, T *sums, bool add) {
    if (cut.levels == 2)
        strassen(pr, cut, STRASSEN_49, share, j0, j1, sums, add);
    else
        strassen(pr, cut, STRASSEN_7, share, j0, j1, sums, add);
}

template <typename T> StrassenCut strassenCut(size_t levels, size_t M, size_t N, size_t K) {
    using Kernel = StrassenKernel<T>;
    const size_t side = size_t(1) << levels;
    return {levels, divUp(M, side), roundUp(divUp(N, side), Kernel::COLUMN_UNIT),
            roundUp(divUp(K, side), Kernel::DEPTH_UNIT)};
}

struct StrassenCopies {
    Scratch a, b, sums;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread alone.
template <typename T>
void strassenAlone(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1, size_t levels) {
    using Kernel = StrassenKernel<T>;
    static constinit thread_local StrassenCopies scratch;
    constexpr size_t W = Simd<T>::W;
    // Transposed operands are copied first, so the product is divided if they are large.
    static const size_t LARGEST = explore("GEMM_SPIECE", 4200);
    const size_t largest = pr.transA || pr.transB ? LARGEST : SIZE_MAX;
    const size_t mcMax = evenPart(i1 - i0, largest), ncMax = roundUp(evenPart(j1 - j0, largest), Kernel::COLUMN_UNIT);
    const size_t kcMax = evenPart(pr.K, largest);
    for (size_t p0 = 0; p0 < pr.K; p0 += kcMax)
        for (size_t ic = i0; ic < i1; ic += mcMax) {
            Problem<T> part = pr;
            part.M = std::min(mcMax, i1 - ic);
            part.K = std::min(kcMax, pr.K - p0);
            part.A = pr.a(ic, p0);
            if (pr.transA) {
                part.lda = rowSkipFor<T>(part.K);
                T *rows = scratch.a.template get<T>((part.M + W) * part.lda);
                Kernel::transpose(part.A, pr.lda, part.M, part.K, rows, part.lda);
                part.A = rows;
                part.transA = false;
            }
            for (size_t jc = j0; jc < j1; jc += ncMax) {
                part.N = std::min(ncMax, j1 - jc);
                part.B = pr.b(p0, jc);
                part.C = pr.c(ic, jc);
                part.ldb = pr.ldb;
                if (pr.transB) {
                    part.ldb = rowSkipFor<T>(part.N);
                    T *rows = scratch.b.template get<T>((part.K + W) * part.ldb);
                    Kernel::transpose(part.B, pr.ldb, part.K, part.N, rows, part.ldb);
                    part.B = rows;
                    part.transB = false;
                }
                const StrassenCut cut = strassenCut<T>(levels, part.M, part.N, part.K);
                const StrassenBlocking<T> blocking(cut.n, cut.k);
                RowShare all(0, cut.m);
                strassen(part, cut, all, 0, cut.n, scratch.sums.template get<T>(cut.m * blocking.skip), p0 != 0);
            }
        }
}

// How often each dimension is halved, and how many threads share the columns and rows of a block.
struct StrassenPlan {
    size_t levels = 0, threadRows = 1, threadColumns = 1;
};

// Estimates the time of all possible plans, relative to the usual way of computing the product.
// Every level saves an eighth of the multiplications. But incomplete blocks are padded, and the
// sums take time: those of B for every row that a thread computes with them, those of A for
// every column of a strip, and those of C for every inner index of a packed block.
template <typename T> StrassenPlan planStrassen(size_t M, size_t N, size_t K, size_t threads) {
    // For tests: a number of levels wherever that is possible.
    static const size_t FORCED = explore("GEMM_STRASSEN", SIZE_MAX);
    constexpr size_t LEAST = 300, COLUMNS = CACHE_LINE / sizeof(T);
    const size_t smallest = std::min({M, N, K});
    StrassenPlan best;
    if (smallest < (FORCED < SIZE_MAX ? 8 : LEAST))
        return best;
    struct Cost {
        double fixed, row, column, depth;
    };
    constexpr Cost COSTS[2][2] = {{{1.0, 15, 7, 3}, {1.0, 24, 20, 12}}, {{0.96, 27, 17, 17}, {0.95, 42, 44, 28}}};
    static const double MARGIN = double(explore("GEMM_MARGIN", 98)) / 100;
    double least = FORCED < SIZE_MAX ? 1e9 : threads > 1 ? MARGIN : 1;
    for (size_t levels = 1; levels <= 2; ++levels) {
        if (FORCED < SIZE_MAX && FORCED != levels)
            continue;
        const Cost &cost = COSTS[sizeof(T) == 1][levels - 1];
        const StrassenCut cut = strassenCut<T>(levels, M, N, K);
        const double products = levels == 1 ? 7 : 49;
        for (size_t rows = 1; rows <= threads; ++rows) {
            if (threads % rows)
                continue;
            const size_t columns = threads / rows,
                         widest = std::min(cut.n, divUp(divUp(cut.n, COLUMNS), columns) * COLUMNS);
            const StrassenBlocking<T> blocking(widest, cut.k);
            const double height = double(cut.m) / rows, width = double(widest) / divUp(widest, blocking.strip);
            const double depth = double(cut.k) / divUp(cut.k, blocking.kc);
            const double time = products * height * widest * cut.k * threads / (double(M) * N * K) *
                                (cost.fixed + cost.row / height + cost.column / width + cost.depth / depth);
            if (time < least) {
                least = time;
                best = {levels, rows, columns};
            }
        }
    }
    return best;
}

// The drivers for integers, for the rows that share gives the calling thread.
template <typename T> void integerTile(const Problem<T> &pr, RowShare &share, size_t j0, size_t j1) {
    const size_t i0 = share.firstRow(), i1 = share.lastRow();
    // If all threads together did not take it, then it does not pay off for their tiles either. But
    // they do not even try for transposed operands.
    const bool worthTrying = pr.threads == 1 || (pr.threads <= 8 && (pr.transA || pr.transB));
    if (const size_t levels = worthTrying ? planStrassen<T>(i1 - i0, j1 - j0, pr.K, 1).levels : 0;
        levels && share.keep())
        return strassenAlone(pr, i0, i1, j0, j1, levels);
    if constexpr (sizeof(T) == 1)
        int8Tile(pr, share, j0, j1);
    else
        winogradTile(pr, share, j0, j1);
}
