// Strassen's algorithm for int8, see strassen.hpp. Included by avx512.hpp inside its
// namespace and target region.
//
// It gains more than for int32 and int64, 16% at 2048. Blocks with as many elements take a
// quarter of the bytes or less, so they are nearer. The kernel takes any bytes, and everything
// is modulo 256, so sums of blocks need no special care.

// Only what sums of blocks need.
template <> struct Simd<uint8_t> {
    using V = __m512i;
    using Mask = __mmask64;
    static constexpr size_t W = 64;
    static V zero() { return _mm512_setzero_si512(); }
    static V load(const uint8_t *p) { return _mm512_loadu_si512(p); }
    static V load(const uint8_t *p, Mask m) { return _mm512_maskz_loadu_epi8(m, p); }
    static void store(uint8_t *p, V v) { _mm512_storeu_si512(p, v); }
    static void store(uint8_t *p, V v, Mask m) { _mm512_mask_storeu_epi8(p, m, v); }
    static V add(V a, V b) { return _mm512_add_epi8(a, b); }
    static V sub(V a, V b) { return _mm512_sub_epi8(a, b); }
    static Mask firstLanes(size_t n) { return firstBytes(n); }
};

struct Int8StrassenScratch {
    Scratch a, b, flags, tables, flips, rowsOfB, c, edgesOfA, edgesOfB;
    LineQueue ahead;
};

// C = A * B, or += if add is set, for operands stored by rows. Sums of B are formed 8 rows at
// a time and packed out of L1, sums of A in chunks of rows, and a row of tiles goes from L1 to
// all blocks of C that need it.
template <size_t COUNT>
void int8Strassen(size_t M, size_t N, size_t K, const uint8_t *A, size_t lda, const uint8_t *B, size_t ldb, uint8_t *C,
                  size_t ldc, bool add, const std::array<StrassenProduct, COUNT> &products, size_t side) {
    using T = uint8_t;
    static constinit thread_local Int8StrassenScratch scratch;
    static const size_t L2 = explore("GEMM_SL2", 576 << 10);
    // A multiple of the rows of a tile and of those that share their flips.
    constexpr size_t ROWS = 48;

    // The last panel of a block may be narrower.
    const size_t m = divUp(M, side), n = roundUp(divUp(N, side), 16), k = roundUp(divUp(K, side), 8);
    const Blocks<T> blocksOfA(A, lda, M, K, side, m, k, scratch.edgesOfA);
    const Blocks<T> blocksOfB(B, ldb, K, N, side, k, n, scratch.edgesOfB);
    // The packed sum of B has to stay in L2, so a wide block is computed in strips.
    const size_t strip = std::min(n, roundUp(divUp(n, divUp(n * k, L2)), I8_NR));

    const size_t rowA = rowSkipFor<T>(k), rowB = rowSkipFor<T>(strip), panelStep = I8_NR * k, flagStep = 8 * k;
    T *sumA = scratch.a.get<T>(ROWS * rowA), *rowsOfB = scratch.rowsOfB.get<T>(16 * rowB);
    const size_t panels = divUp(strip, I8_NR);
    T *packedB = scratch.b.get<T>(panels * panelStep), *flags = scratch.flags.get<T>(panels * flagStep);
    T *tables = scratch.tables.get<T>(divUp(k, 64) * FLIP_BLOCK);
    T *result = scratch.c.get<T>(I8_MR * rowB);
    const Flips flips{scratch.flips.get<T>(2 * FLIP_ROWS / 8 * panels * I8_NR), panels * I8_NR};
    bool written[4][4] = {};
    // Rows p to p + 7 of the packed block. In a narrower panel they are closer together.
    const auto packEight = [&](const Problem<T> &rows, size_t p, size_t width) __attribute__((target(TARGET_ISA))) {
        const size_t whole = width / I8_NR * I8_NR;
        if (whole)
            packInt8Block(rows, 0, 8, 0, whole, packedB + p * I8_NR, panelStep, flags + p * 8, flagStep);
        if (whole < width)
            packInt8Block(rows, 0, 8, whole, width - whole, packedB + whole / I8_NR * panelStep + p * (width - whole),
                          panelStep, flags + whole / I8_NR * flagStep + p * 8, flagStep);
    };
    LineQueue &ahead = scratch.ahead;
    ahead.begin(SIZE_MAX, sumA, k / 4);

    for (const StrassenProduct &product : products) {
        const SumTerms<T> termsOfA(blocksOfA, product.a), termsOfB(blocksOfB, product.b);
        const FormSum<T> formA = chooseFormSum<T>(product.a), formB = chooseFormSum<T>(product.b);
        for (size_t left = 0; left < n; left += strip) {
            const size_t width = std::min(strip, n - left);
            const Problem<T> eightRows{0, 0, 0, nullptr, 0, false, rowsOfB, rowB, false, nullptr, 0};
            for (size_t p = 0; p < k; p += 8) {
                formB(termsOfB, p, left, 8, width, width, 0, rowsOfB, rowB);
                packEight(eightRows, p, width);
            }
            for (size_t top = 0; top < m; top += ROWS) {
                const size_t rows = std::min(ROWS, m - top);
                formA(termsOfA, top, 0, rows, k, k, 0, sumA, rowA);
                // The tables stay in L1 this way.
                for (size_t p = 0; p < k; p += 512) {
                    const size_t depth = std::min<size_t>(512, k - p);
                    tabulateLowBits(sumA + p, rowA, rows, depth, tables);
                    withConstant<ROWS / 8>(
                        divUp(rows, 8), [&]<size_t E>(Constant<E>) __attribute__((target(TARGET_ISA))) {
                            for (size_t w = 0; w < divUp(width, I8_NR); ++w)
                                lookUpFlips<E>(divUp(depth, 8), tables, flags + w * flagStep + p * 8,
                                               flips.eightRows(0) + w * 64, flips.skip, p != 0);
                        });
                }
                const EvenCut heights(rows, divUp(rows, I8_MR));
                for (size_t r = 0, i = 0; i < rows; ++r) {
                    const size_t mr = heights[r];
                    ahead.restart(4 * I8_MR * ((k + width) / CACHE_LINE + 2), k / 4);
                    // The sums of A for the next chunk are formed all at once.
                    const size_t nextOfA = top + ROWS + i, nextOfC = top + i + mr;
                    if (nextOfA < m)
                        for (size_t t = 0; t < product.a.count; ++t)
                            ahead.addRows(termsOfA.first[t] + nextOfA * termsOfA.skip[t], termsOfA.skip[t],
                                          std::min(mr, m - nextOfA), k);
                    if (nextOfC < m)
                        for (size_t t = 0; t < product.c.count; ++t) {
                            const StrassenTerm &term = product.c.terms[t];
                            if (const size_t at = term.row * m + nextOfC; at < M)
                                ahead.addRows(C + at * ldc + term.column * n + left, ldc, std::min(I8_MR, M - at),
                                              width);
                        }
                    ahead.finish(k / 4);
                    INT8_KERNELS[mr - 1](k, width, sumA + i * rowA, rowA, packedB, panelStep, result, rowB, flips, i,
                                         false, ahead);
                    for (size_t t = 0; t < product.c.count; ++t) {
                        const StrassenTerm &term = product.c.terms[t];
                        const size_t at = term.row * m + top + i, start = term.column * n + left;
                        if (at >= M || start >= N)
                            continue;
                        for (size_t x = 0; x < std::min(mr, M - at); ++x)
                            moveRow(C + (at + x) * ldc + start, result + x * rowB, std::min(width, N - start),
                                    term.minus, add || written[term.row][term.column]);
                    }
                    i += mr;
                }
            }
        }
        for (size_t t = 0; t < product.c.count; ++t)
            written[product.c.terms[t].row][product.c.terms[t].column] = true;
    }
}

// How often a tile is halved. Every level saves an eighth of the multiplications, but reads
// the blocks from L3 more often, and with more threads than on one socket that is slower.
inline size_t int8StrassenLevels(size_t M, size_t N, size_t K, size_t threads) {
    static const size_t LEVELS = explore("GEMM_LEVELS", 2), SMALLEST = explore("GEMM_SMALLEST", 480);
    static const size_t MOST_THREADS = explore("GEMM_STHREADS", 12);
    const size_t least = std::min({M, N, K}), possible = least >= 3 * SMALLEST ? 2 : least >= 2 * SMALLEST ? 1 : 0;
    return threads > MOST_THREADS ? 0 : std::min(LEVELS, possible);
}

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread, in chunks that are
// cut into 2 or 4 blocks each way.
inline void int8StrassenTile(const Problem<uint8_t> &pr, size_t i0, size_t i1, size_t j0, size_t j1, size_t levels) {
    static constinit thread_local StrassenCopies copies;
    static const size_t LEAF = explore("GEMM_LEAF", 1000);
    const size_t side = size_t(1) << levels, largest = side * LEAF * 5 / 4;
    const size_t mcMax = evenPart(i1 - i0, largest), ncMax = roundUp(evenPart(j1 - j0, largest), 16);
    const size_t kcMax = evenPart(pr.K, largest);
    for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
        const size_t kc = std::min(kcMax, pr.K - p0);
        for (size_t ic = i0; ic < i1; ic += mcMax) {
            const size_t mc = std::min(mcMax, i1 - ic);
            const uint8_t *a = pr.a(ic, p0);
            size_t lda = pr.lda;
            if (pr.transA) {
                lda = rowSkipFor<uint8_t>(kc);
                uint8_t *rows = copies.a.get<uint8_t>(mc * lda);
                transposeBytes(a, pr.lda, kc, mc, rows, lda);
                a = rows;
            }
            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc);
                const uint8_t *b = pr.b(p0, jc);
                size_t ldb = pr.ldb;
                if (pr.transB) {
                    ldb = rowSkipFor<uint8_t>(nc);
                    uint8_t *rows = copies.b.get<uint8_t>(kc * ldb);
                    transposeBytes(b, pr.ldb, nc, kc, rows, ldb);
                    b = rows;
                }
                if (levels == 2)
                    int8Strassen(mc, nc, kc, a, lda, b, ldb, pr.c(ic, jc), pr.ldc, p0 != 0, STRASSEN_49, side);
                else
                    int8Strassen(mc, nc, kc, a, lda, b, ldb, pr.c(ic, jc), pr.ldc, p0 != 0, STRASSEN_7, side);
            }
        }
    }
}
