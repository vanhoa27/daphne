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

// One operand cut into side x side equal blocks. Where the matrix ends inside a
// block, that block is a copy completed with zeros. So the loops that form sums,
// which handle short rows by the hundred thousand, need no check for the edge.
template <typename T> struct Blocks {
    const T *first[4][4];
    size_t skip[4][4];

    Blocks(const T *matrix, size_t matrixSkip, size_t rows, size_t columns, size_t side, size_t blockRows,
           size_t blockColumns, Scratch &scratch) {
        const size_t copySkip = rowSkipFor<T>(blockColumns), copySize = blockRows * copySkip;
        T *copy = nullptr;
        for (size_t r = 0; r < side; ++r)
            for (size_t c = 0; c < side; ++c) {
                const size_t top = r * blockRows, left = c * blockColumns;
                first[r][c] = matrix + top * matrixSkip + left;
                skip[r][c] = matrixSkip;
                if (top + blockRows <= rows && left + blockColumns <= columns)
                    continue;
                // At most the last row and the last column of blocks.
                if (!copy)
                    copy = scratch.template get<T>((2 * side - 1) * copySize);
                const size_t height = top < rows ? std::min(blockRows, rows - top) : 0;
                const size_t width = left < columns ? std::min(blockColumns, columns - left) : 0;
                std::fill_n(copy, copySize, T(0));
                for (size_t i = 0; i < height && width; ++i)
                    std::copy_n(first[r][c] + i * matrixSkip, width, copy + i * copySkip);
                first[r][c] = copy;
                skip[r][c] = copySkip;
                copy += copySize;
            }
    }
};

// The blocks of one sum. The first term is always positive, and in a sum of four
// the signs multiply, because it stems from two levels: + SECOND THIRD
// SECOND * THIRD. So a sum of one, two or four terms has only 1, 2 or 4 patterns.
template <typename T> struct SumTerms {
    const T *first[4];
    size_t skip[4];

    SumTerms(const Blocks<T> &blocks, const StrassenProduct::Sum &sum) {
        for (size_t t = 0; t < 4; ++t) {
            const StrassenTerm &term = sum.terms[std::min<size_t>(t, sum.count - 1)];
            first[t] = blocks.first[term.row][term.column];
            skip[t] = blocks.skip[term.row][term.column];
        }
    }
};

// Forms rows x columns of a sum, starting at element (row, column). In every row,
// runs of runLength elements go to places runStep apart: the panels of B, or a
// single run for A. Writes whole vectors, but reads nothing past the block.
template <typename T, size_t COUNT, bool SECOND, bool THIRD>
void formSumAs(const SumTerms<T> &terms, size_t row, size_t column, size_t rows, size_t columns, size_t runLength,
               size_t runStep, T *dst, size_t dstSkip) {
    using S = Simd<T>;
    constexpr size_t W = S::W;
    const auto last = S::firstLanes(columns - (divUp(columns, W) - 1) * W);
    const T *x[4], *ahead[4];
    for (size_t t = 0; t < COUNT; ++t) {
        x[t] = terms.first[t] + row * terms.skip[t] + column;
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
using FormSum = void (*)(const SumTerms<T> &, size_t, size_t, size_t, size_t, size_t, size_t, T *, size_t);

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

struct StrassenScratch {
    Scratch a, b, c, terms, edgesOfA, edgesOfB;
    LineQueue ahead;
};

// C = A * B, or += if add is set, for operands stored by rows. The table belongs
// to a side x side grid of blocks.
//
// Every product is computed in strips of columns, whose packed sum of B stays in
// L2. All blocks come out of L3 or memory, up to four for each sum, so nothing may
// wait for them. While the kernel works on one strip, it prefetches rows of B for
// the next one, and after every row of tiles a slice of that strip is formed in a
// second buffer. Rows of A and C are prefetched one row of tiles ahead.
template <typename T, size_t COUNT>
void strassen(size_t M, size_t N, size_t K, const T *A, size_t lda, const T *B, size_t ldb, T *C, size_t ldc, bool add,
              const std::array<StrassenProduct, COUNT> &products, size_t side) {
    using S = Simd<T>;
    using Kernels = WinogradKernels<T>;
    constexpr size_t W = S::W, MR = Kernels::MR, NV = Kernels::NV, NR = NV * W;
    static thread_local StrassenScratch scratch;
    static const size_t STRIP = explore("GEMM_SL2", 288 << 10) / sizeof(T);

    const size_t m = divUp(M, side), n = roundUp(divUp(N, side), W), k = roundUp(divUp(K, side), 2);
    const Blocks<T> blocksOfA(A, lda, M, K, side, m, k, scratch.edgesOfA);
    const Blocks<T> blocksOfB(B, ldb, K, N, side, k, n, scratch.edgesOfB);
    const size_t strip = std::min(n, roundUp(divUp(n, divUp(n * k, STRIP)), NR)), strips = divUp(n, strip);

    const size_t rowA = rowSkipFor<T>(k), rowC = rowSkipFor<T>(strip), rowPanels = divUp(m, MR);
    // The sum of A is formed row by row during the first strip and kept for others.
    T *sumA = scratch.a.template get<T>((strips > 1 ? m : MR) * rowA);
    T *current = scratch.b.template get<T>(2 * k * strip), *upcoming = current + k * strip;
    T *result = scratch.c.template get<T>(MR * rowC);
    T *columnTerms = scratch.terms.template get<T>(strip + NR + m), *rowTerms = columnTerms + strip + NR;
    bool written[4][4] = {};
    LineQueue &ahead = scratch.ahead;
    ahead.begin(SIZE_MAX, sumA, k);

    struct Job {
        const StrassenProduct &product;
        size_t left, width;
    };
    const size_t jobs = COUNT * strips;
    const auto jobAt = [&](size_t x) {
        const size_t left = x % strips * strip;
        return Job{products[x / strips], left, std::min(strip, n - left)};
    };
    const auto formRowsOfB = [&](const Job &job, size_t from, size_t to, T *dst) {
        const SumTerms<T> terms(blocksOfB, job.product.b);
        const FormSum<T> form = chooseFormSum<T>(job.product.b);
        const size_t whole = job.width / NR * NR, rest = job.width - whole;
        if (whole)
            form(terms, from, job.left, to - from, whole, NR, NR * k, dst + from * NR, NR);
        if (rest)
            form(terms, from, job.left + whole, to - from, rest, rest, 0, dst + whole * k + from * rest, rest);
    };
    const size_t slice = divUp(k, rowPanels), linesA = k * sizeof(T) / CACHE_LINE + 2;
    const size_t linesC = strip * sizeof(T) / CACHE_LINE + 2, queueLines = 4 * (MR * (linesA + linesC) + slice * linesC);

    formRowsOfB(jobAt(0), 0, k, current);
    for (size_t x = 0; x < jobs; ++x, std::swap(current, upcoming)) {
        const Job job = jobAt(x);
        const SumTerms<T> termsOfA(blocksOfA, job.product.a);
        const FormSum<T> formA = chooseFormSum<T>(job.product.a);
        const bool lastJob = x + 1 == jobs;
        const Job nextJob = jobAt(lastJob ? x : x + 1);
        const SumTerms<T> nextTermsOfB(blocksOfB, nextJob.product.b);

        for (size_t j = 0; j < job.width; j += NR)
            panelTerms(current + j * k, k, std::min(NV, (job.width - j) / W), columnTerms + j);
        for (size_t r = 0, i = 0; r < rowPanels; ++r) {
            const size_t mr = (m - i) / (rowPanels - r);
            T *rowsOfA = sumA + (strips > 1 ? i * rowA : 0);
            if (job.left == 0) {
                formA(termsOfA, i, 0, mr, k, k, 0, rowsOfA, rowA);
                for (size_t y = 0; y < mr; ++y)
                    rowTerms[i + y] = rowTerm(rowsOfA + y * rowA, k);
            }

            ahead.restart(queueLines, k);
            const size_t next = i + mr, from = std::min(k, r * slice), to = std::min(k, from + slice);
            if (!lastJob)
                for (size_t t = 0; t < nextJob.product.b.count; ++t)
                    ahead.addRows(nextTermsOfB.first[t] + from * nextTermsOfB.skip[t] + nextJob.left,
                                  nextTermsOfB.skip[t] * sizeof(T), to - from, nextJob.width * sizeof(T));
            if (next < m) {
                const size_t rows = std::min(MR, m - next);
                if (job.left == 0)
                    for (size_t t = 0; t < job.product.a.count; ++t)
                        ahead.addRows(termsOfA.first[t] + next * termsOfA.skip[t], termsOfA.skip[t] * sizeof(T), rows,
                                      k * sizeof(T));
                else
                    ahead.addRows(sumA + next * rowA, rowA * sizeof(T), rows, k * sizeof(T));
                for (size_t t = 0; t < job.product.c.count; ++t) {
                    const StrassenTerm &term = job.product.c.terms[t];
                    const size_t top = term.row * m + next;
                    if (top < M)
                        ahead.addRows(C + top * ldc + term.column * n + job.left, ldc * sizeof(T), std::min(MR, M - top),
                                      job.width * sizeof(T));
                }
            }
            ahead.finish(k);
            for (size_t j = 0; j < job.width; j += NR) {
                const size_t vectors = std::min(NV, (job.width - j) / W);
                Kernels::table[vectors - 1][mr - 1](k, rowsOfA, rowA, current + j * k, rowTerms + i, columnTerms + j,
                                                    result + j, rowC, S::firstLanes(W), false, ahead.take(k));
            }
            for (size_t t = 0; t < job.product.c.count; ++t) {
                const StrassenTerm &term = job.product.c.terms[t];
                const size_t top = term.row * m + i, start = term.column * n + job.left;
                if (top >= M || start >= N)
                    continue;
                const size_t rows = std::min(mr, M - top), columns = std::min(job.width, N - start);
                for (size_t y = 0; y < rows; ++y)
                    moveRow(C + (top + y) * ldc + start, result + y * rowC, columns, term.minus,
                            add || written[term.row][term.column]);
            }
            if (!lastJob && from < to)
                formRowsOfB(nextJob, from, to, upcoming);
            i += mr;
        }
        if (job.left + job.width == n)
            for (size_t t = 0; t < job.product.c.count; ++t)
                written[job.product.c.terms[t].row][job.product.c.terms[t].column] = true;
    }
}

struct StrassenCopies {
    Scratch a, b;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread, with
// Strassen's algorithm if the tile is large enough for it.
template <typename T> void integerTile(const Problem<T> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    static thread_local StrassenCopies copies;
    static const size_t LEVELS = explore("GEMM_LEVELS", 2), LEAF = explore("GEMM_LEAF", sizeof(T) == 4 ? 500 : 320),
                        SMALLEST = explore("GEMM_SMALLEST", 224);
    constexpr size_t W = Simd<T>::W;

    const size_t M = i1 - i0, N = j1 - j0, least = std::min({M, N, pr.K});
    static const size_t FEW = explore("GEMM_FEWI", sizeof(T) == 4 ? 8 : 24);
    if (M <= FEW)
        return fewRows<IntStreamKernels<T>>(pr, i0, i1, j0, j1);
    // Every level touches the blocks more often than the plain algorithm, out of
    // L3. With many threads there is too little of it left for each: on 24, two
    // levels are up to 20% slower than none.
    static const size_t MOST_THREADS = explore("GEMM_STHREADS", 8);
    const size_t possible = least >= 4 * SMALLEST ? 2 : least >= 2 * SMALLEST ? 1 : 0;
    const size_t levels = pr.threads > MOST_THREADS ? 0 : std::min(LEVELS, possible);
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
