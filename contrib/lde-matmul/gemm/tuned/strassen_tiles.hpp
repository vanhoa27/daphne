// Strassen's algorithm inside the packed panels, for integers modulo 2^32 and
// 2^64. Included once per instruction set, inside its namespace and target region.
//
// Strassen usually recurses on halves of the whole matrix. Its additions then run
// over large blocks and cost memory traffic. Here the recursion sits at the other
// end: SIDE x SIDE tiles form one macro tile, and the packed panels hold, instead
// of the elements of A and B, the sums each of the 7 (or 49) products needs. An
// element of B is added up once while packing and then used for all rows of A, and
// the products are combined in L1. What it costs is space: the panels grow by 7/4
// per level.
//
// Exact modulo 2^n. Not for floats, see strassen.hpp.

// The sums of the seven products, for one vector of each quarter.
template <class S, bool OF_A> struct SevenSums {
    using V = typename S::V;
    [[gnu::always_inline]] static void form(V x00, V x01, V x10, V x11, V (&sums)[7]) {
        // The same terms as STRASSEN_7.
        sums[0] = S::add(x00, x11);
        sums[1] = OF_A ? S::add(x10, x11) : x00;
        sums[2] = OF_A ? x00 : S::sub(x01, x11);
        sums[3] = OF_A ? x11 : S::sub(x10, x00);
        sums[4] = OF_A ? S::add(x00, x01) : x11;
        sums[5] = OF_A ? S::sub(x10, x00) : S::add(x00, x01);
        sums[6] = OF_A ? S::sub(x01, x11) : S::add(x10, x11);
    }
};

// out[r][0, n) = sum of product r over the SIDE x SIDE runs in. Reads nothing past
// n, but writes whole vectors.
template <typename T, size_t LEVELS, bool OF_A> struct SumFormer {
    static constexpr size_t SIDE = size_t(1) << LEVELS, COUNT = LEVELS == 2 ? 49 : 7;
    using S = Simd<T>;
    using V = typename S::V;

    static void run(const T *const (&in)[SIDE][SIDE], T *const *out, size_t n) {
        constexpr size_t W = S::W;
        for (size_t j = 0; j < n; j += W) {
            if (j + W <= n)
                step([&](size_t a, size_t b) __attribute__((always_inline)) { return S::load(in[a][b] + j); }, out, j);
            else
                step([&, mask = S::firstLanes(n - j)](size_t a, size_t b)
                         __attribute__((always_inline)) { return S::load(in[a][b] + j, mask); },
                     out, j);
        }
    }

  private:
    template <class Load> [[gnu::always_inline]] static void step(const Load &load, T *const *out, size_t j) {
        if constexpr (LEVELS == 1) {
            V sums[7];
            SevenSums<S, OF_A>::form(load(0, 0), load(0, 1), load(1, 0), load(1, 1), sums);
#pragma GCC unroll 7
            for (size_t r = 0; r < 7; ++r)
                S::store(out[r] + j, sums[r]);
        } else {
            V outer[2][2][7];
#pragma GCC unroll 2
            for (size_t a = 0; a < 2; ++a)
#pragma GCC unroll 2
                for (size_t b = 0; b < 2; ++b)
                    SevenSums<S, OF_A>::form(load(a, b), load(a, 2 + b), load(2 + a, b), load(2 + a, 2 + b),
                                             outer[a][b]);
#pragma GCC unroll 7
            for (size_t x = 0; x < 7; ++x) {
                V sums[7];
                SevenSums<S, OF_A>::form(outer[0][0][x], outer[0][1][x], outer[1][0][x], outer[1][1][x], sums);
#pragma GCC unroll 7
                for (size_t y = 0; y < 7; ++y)
                    S::store(out[7 * x + y] + j, sums[y]);
            }
        }
    }
};

struct TileStrassenScratch {
    Scratch a, b, tiles, edges;
    LineQueue ahead;
};

// C = A * B, or += if add is set, for operands stored by rows, with macro tiles of
// SIDE x SIDE tiles.
template <typename T, size_t LEVELS, size_t ROWS, size_t VECTORS>
void strassenTiles(size_t M, size_t N, size_t K, const T *A, size_t lda, const T *B, size_t ldb, T *C, size_t ldc,
                   bool add) {
    using S = Simd<T>;
    using Kernels = WinogradKernels<T, ROWS, VECTORS>;
    constexpr size_t W = S::W, SIDE = size_t(1) << LEVELS, COUNT = LEVELS == 2 ? 49 : 7;
    const StrassenProduct *products = LEVELS == 2 ? STRASSEN_49.data() : STRASSEN_7.data();
    static thread_local TileStrassenScratch scratch;
    static const size_t KC = explore("GEMM_TKC", 256), MC = explore("GEMM_TMC", 1000);

    // Whole steps of the kernel in every part of the depth; only the last block
    // may be padded.
    const size_t kcMax = std::min(roundUp(K, 2 * SIDE), KC);
    const size_t mcMax = roundUp(divUp(M, divUp(M, MC)), SIDE);
    const size_t macroRows = SIDE * ROWS, macroColumns = SIDE * VECTORS * W;
    const size_t rowSkip = roundUp(kcMax / SIDE, W);
    const size_t panelsA = divUp(mcMax, macroRows), panelSizeA = COUNT * (ROWS * rowSkip + roundUp(ROWS, W));
    const size_t panelSizeB = COUNT * (kcMax / SIDE + 1) * VECTORS * W;
    T *packedA = scratch.a.template get<T>(panelsA * panelSizeA), *packedB = scratch.b.template get<T>(panelSizeB);
    // One result of the kernel, and the macro tile it is added to.
    constexpr size_t RESULT_SKIP = VECTORS * W, MACRO_SKIP = SIDE * VECTORS * W;
    T *result = scratch.tiles.template get<T>(ROWS * RESULT_SKIP + SIDE * ROWS * MACRO_SKIP);
    T *macro = result + ROWS * RESULT_SKIP;
    const size_t longest = std::max(rowSkip, VECTORS * W);
    T *zeros = scratch.edges.template get<T>((SIDE + 1) * longest), *edges = zeros + longest;
    std::fill_n(zeros, longest, T(0));

    for (size_t ic = 0; ic < M; ic += mcMax) {
        const size_t mc = std::min(mcMax, M - ic);
        const size_t quads = divUp(mc, SIDE), rowPanels = divUp(quads, ROWS);
        for (size_t p0 = 0; p0 < K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, K - p0), k = roundUp(divUp(kc, SIDE), 2);

            for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                const size_t mr = (quads - i) / (rowPanels - r);
                T *sums = packedA + r * panelSizeA, *terms = sums + COUNT * ROWS * rowSkip;
                for (size_t x = 0; x < mr; ++x) {
                    const T *in[SIDE][SIDE];
                    T *out[COUNT];
                    for (size_t g = 0; g < SIDE; ++g) {
                        const size_t row = SIDE * i + g * mr + x;
                        for (size_t q = 0; q < SIDE; ++q) {
                            const size_t have = row < mc && q * k < kc ? std::min(k, kc - q * k) : 0;
                            in[g][q] = have ? A + (ic + row) * lda + p0 + q * k : zeros;
                            if (have && have < k) {
                                std::fill_n(std::copy_n(in[g][q], have, edges + g * longest), k - have, T(0));
                                in[g][q] = edges + g * longest;
                            }
                        }
                    }
                    for (size_t s = 0; s < COUNT; ++s)
                        out[s] = sums + (s * ROWS + x) * rowSkip;
                    SumFormer<T, LEVELS, true>::run(in, out, k);
                    for (size_t s = 0; s < COUNT; ++s)
                        terms[s * roundUp(ROWS, W) + x] = rowTerm(out[s], k);
                }
                i += mr;
            }

            for (size_t jc = 0; jc < N; jc += macroColumns) {
                const size_t nc = std::min(macroColumns, N - jc);
                const size_t vectors = divUp(divUp(nc, W), SIDE), nr = vectors * W;
                T *termsB = packedB + COUNT * k * nr;
                for (size_t p = 0; p < k; ++p) {
                    const T *in[SIDE][SIDE];
                    T *out[COUNT];
                    for (size_t q = 0; q < SIDE; ++q) {
                        const size_t row = q * k + p;
                        for (size_t g = 0; g < SIDE; ++g) {
                            const size_t have = row < kc && g * nr < nc ? std::min(nr, nc - g * nr) : 0;
                            in[q][g] = have ? B + (p0 + row) * ldb + jc + g * nr : zeros;
                            if (have && have < nr) {
                                std::fill_n(std::copy_n(in[q][g], have, edges + q * longest), nr - have, T(0));
                                in[q][g] = edges + q * longest;
                            }
                        }
                    }
                    for (size_t s = 0; s < COUNT; ++s)
                        out[s] = packedB + (s * k + p) * nr;
                    SumFormer<T, LEVELS, false>::run(in, out, nr);
                }
                for (size_t s = 0; s < COUNT; ++s)
                    panelTerms(packedB + s * k * nr, k, vectors, termsB + s * nr);

                for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                    const size_t mr = (quads - i) / (rowPanels - r);
                    const T *sums = packedA + r * panelSizeA, *terms = sums + COUNT * ROWS * rowSkip;
                    LineQueue &ahead = scratch.ahead;
                    const size_t nextB = divUp(kc, rowPanels);
                    ahead.restart((macroRows + nextB) * (nc * sizeof(T) / CACHE_LINE + 1), k);
                    const size_t next = SIDE * (i + mr);
                    if (next < mc)
                        ahead.addRows(C + (ic + next) * ldc + jc, ldc * sizeof(T), std::min(macroRows, mc - next),
                                      nc * sizeof(T));
                    if (jc + macroColumns < N && r * nextB < kc)
                        ahead.addRows(B + (p0 + r * nextB) * ldb + jc + macroColumns, ldb * sizeof(T),
                                      std::min(nextB, kc - r * nextB), nc * sizeof(T));
                    ahead.finish(result, k);

                    bool written[SIDE][SIDE] = {};
                    for (size_t s = 0; s < COUNT; ++s) {
                        Kernels::table[vectors - 1][mr - 1](k, sums + s * ROWS * rowSkip, rowSkip,
                                                            packedB + s * k * nr, terms + s * roundUp(ROWS, W),
                                                            termsB + s * nr, result, RESULT_SKIP, S::firstLanes(W),
                                                            false, ahead.take(k));
                        for (size_t t = 0; t < products[s].c.count; ++t) {
                            const StrassenTerm &term = products[s].c.terms[t];
                            T *to = macro + term.row * mr * MACRO_SKIP + term.column * nr;
                            for (size_t x = 0; x < mr; ++x)
                                moveRow(to + x * MACRO_SKIP, result + x * RESULT_SKIP, nr, term.minus,
                                        written[term.row][term.column]);
                            written[term.row][term.column] = true;
                        }
                    }
                    const size_t rows = std::min(SIDE * mr, mc - SIDE * i);
                    for (size_t x = 0; x < rows; ++x)
                        moveRow(C + (ic + SIDE * i + x) * ldc + jc, macro + x * MACRO_SKIP, nc, false, add || p0 != 0);
                    i += mr;
                }
            }
        }
    }
}
