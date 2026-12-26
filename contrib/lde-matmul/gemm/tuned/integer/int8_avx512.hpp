// 8-bit integer GEMM modulo 256. Included by avx512.hpp inside its namespace and
// target region.
//
// vpmaddubsw multiplies 64 pairs of bytes and adds neighbours to 16 bits. That
// is twice what 16-bit multiplication gets done, but the sum of two products
// saturates once it leaves the 16-bit range, and then its low 8 bits are wrong.
// So B is split while it is packed:
//
//   b = b' + 128 f   with b' in [-64, 63] and f in {0, 1}   (modulo 256)
//
// a * b' never saturates for a in [0, 255], and since only the low 8 bits
// matter, a * 128 f is 128 if both f and the lowest bit of a are set, else 0.
// What is left to add is 128 * parity(lowBits(A) * F): a product of two matrices
// of bits, which costs 3% of the product of bytes. Its result is called flips.

constexpr size_t I8_MR = 6, I8_NR = 64;
// Flips are computed for so many rows at a time.
constexpr size_t FLIP_ROWS = 64;
constexpr __mmask64 ODD_BYTES = 0xAAAAAAAAAAAAAAAA;
constexpr __mmask32 ODD_WORDS = 0xAAAAAAAA;

// Transposes the 4 x 4 bytes in every 32-bit lane of four vectors. From rows
// p..p+3 it makes vectors that hold four consecutive inner indices per lane, as
// the kernel needs, with columns 4l + k in lane l of vector k. That order lets
// the kernel merge its four result vectors with shifts and blends alone.
inline void transposeBytesInLanes(__m512i (&r)[4]) {
    const __m512i a = _mm512_mask_blend_epi8(ODD_BYTES, r[0], _mm512_slli_epi16(r[1], 8));
    const __m512i b = _mm512_mask_blend_epi8(ODD_BYTES, _mm512_srli_epi16(r[0], 8), r[1]);
    const __m512i c = _mm512_mask_blend_epi8(ODD_BYTES, r[2], _mm512_slli_epi16(r[3], 8));
    const __m512i d = _mm512_mask_blend_epi8(ODD_BYTES, _mm512_srli_epi16(r[2], 8), r[3]);
    r[0] = _mm512_mask_blend_epi16(ODD_WORDS, a, _mm512_slli_epi32(c, 16));
    r[1] = _mm512_mask_blend_epi16(ODD_WORDS, b, _mm512_slli_epi32(d, 16));
    r[2] = _mm512_mask_blend_epi16(ODD_WORDS, _mm512_srli_epi32(a, 16), c);
    r[3] = _mm512_mask_blend_epi16(ODD_WORDS, _mm512_srli_epi32(b, 16), d);
}

// The results of one row from its four sums. Every 32-bit lane of a sum has two
// 16-bit halves to add up, and of that only the low byte counts. The lowest byte
// of lane l has to be that of sums[0], the next one that of sums[1], and so on.
// A multiply-add with weights 1 and 1 adds the halves, one with 256 and 256 also
// moves the result up by a byte.
[[gnu::always_inline]] inline __m512i mergeSums(const __m512i (&sums)[4]) {
    const __m512i once = _mm512_set1_epi16(1), up = _mm512_set1_epi16(256), lowest = _mm512_set1_epi32(0xFF);
    // Bitwise choice: low ? x : y.
    const __m512i low =
        _mm512_ternarylogic_epi32(lowest, _mm512_madd_epi16(sums[0], once), _mm512_madd_epi16(sums[1], up), 0xCA);
    const __m512i high =
        _mm512_ternarylogic_epi32(lowest, _mm512_madd_epi16(sums[2], once), _mm512_madd_epi16(sums[3], up), 0xCA);
    return _mm512_mask_blend_epi16(ODD_WORDS, low, _mm512_slli_epi32(high, 16));
}

// Vectors of 64 equal bytes with one bit set.
struct SingleBits {
    alignas(64) uint8_t of[8][64];
};
inline constexpr SingleBits SINGLE_BITS = [] {
    SingleBits bits{};
    for (size_t b = 0; b < 8; ++b)
        for (uint8_t &byte : bits.of[b])
            byte = uint8_t(1 << b);
    return bits;
}();

// The flips of one row of C: one bit of every byte, with a byte per column.
struct RowFlips {
    const uint8_t *bytes, *bit;

    [[gnu::always_inline]] __mmask64 of(size_t panel) const {
        return _mm512_test_epi8_mask(_mm512_load_si512(bit), _mm512_load_si512(bytes + panel * 64));
    }
};

// The flips of the last 2 FLIP_ROWS rows. A byte belongs to 8 rows and a column.
struct Flips {
    uint8_t *bytes;
    size_t skip;

    uint8_t *eightRows(size_t firstRow) const { return bytes + firstRow / 8 % (2 * FLIP_ROWS / 8) * skip; }
    RowFlips row(size_t i) const { return {eightRows(i), SINGLE_BITS.of[i % 8]}; }
};

constexpr uint64_t firstBytes(size_t n) { return ~uint64_t(0) >> (64 - n); }

// Vectors of 16 columns in a panel. More than 48 columns take a whole one.
constexpr size_t int8Vectors(size_t cols) { return cols > 48 ? 4 : divUp(cols, 16); }

// acc += x * y for four consecutive inner indices, x being one row of A.
template <size_t NV> [[gnu::always_inline]] inline void int8Row(__m512i x, const __m512i (&y)[NV], __m512i (&acc)[NV]) {
#pragma GCC unroll 4
    for (size_t v = 0; v < NV; ++v)
        acc[v] = _mm512_add_epi16(acc[v], _mm512_maddubs_epi16(x, y[v]));
}

// C[MR x 16 NV] = A[MR x kc] * B[kc x 16 NV], or += if add is set. A is read in
// place. Panels of four vectors have their columns interleaved as described for
// transposeBytesInLanes; in narrower ones, vector v holds columns 16 v to 16 v + 15.
// Fetches kc / 4 lines of ahead.
template <size_t MR, size_t NV>
[[gnu::always_inline]] inline void int8TileKernel(size_t kc, const uint8_t *a, size_t lda, const uint8_t *b, uint8_t *c,
                                                  size_t ldc, __mmask64 columns, const RowFlips (&flips)[MR],
                                                  size_t panel, bool add, const char *const *ahead) {
    __m512i acc[MR][NV];
#pragma GCC unroll 8
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 4
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = _mm512_setzero_si512();

    for (; kc >= 4; kc -= 4, a += 4, b += 64 * NV, ++ahead) {
        fetchLine(*ahead);
        __m512i y[NV];
#pragma GCC unroll 4
        for (size_t v = 0; v < NV; ++v)
            y[v] = _mm512_load_si512(b + v * 64);
        // Straight from memory: a broadcast from a general register would take
        // port 5 away from the arithmetic.
#pragma GCC unroll 8
        for (size_t i = 0; i < MR; ++i)
            int8Row(_mm512_broadcastd_epi32(_mm_loadu_si32(a + i * lda)), y, acc[i]);
    }
    // The last step may cover fewer than 4 inner indices. B is padded with
    // zeros there, but A may end right behind them.
    if (kc) {
        __m512i y[NV];
#pragma GCC unroll 4
        for (size_t v = 0; v < NV; ++v)
            y[v] = _mm512_load_si512(b + v * 64);
#pragma GCC unroll 8
        for (size_t i = 0; i < MR; ++i) {
            // Not memcpy: with a variable length that is a call, and all sums would
            // have to be saved around it.
            const __m128i four = _mm_maskz_loadu_epi8(__mmask16((1 << kc) - 1), a + i * lda);
            int8Row(_mm512_broadcastd_epi32(four), y, acc[i]);
        }
    }

    // Unrolled, or the accumulators would live in memory to be indexed by row,
    // and the loop above would store them in every step.
#pragma GCC unroll 8
    for (size_t i = 0; i < MR; ++i, c += ldc) {
        const __mmask64 flip = flips[i].of(panel);
        if constexpr (NV == 4) {
            __m512i r = mergeSums(acc[i]);
            r = _mm512_mask_add_epi8(r, flip, r, _mm512_set1_epi8(-128));
            if (add)
                r = _mm512_add_epi8(r, _mm512_maskz_loadu_epi8(columns, c));
            _mm512_mask_storeu_epi8(c, columns, r);
        } else {
#pragma GCC unroll 4
            for (size_t v = 0; v < NV; ++v) {
                const __mmask16 some = __mmask16(columns >> (16 * v));
                __m128i r = _mm512_cvtepi32_epi8(_mm512_madd_epi16(acc[i][v], _mm512_set1_epi16(1)));
                r = _mm_mask_add_epi8(r, __mmask16(flip >> (16 * v)), r, _mm_set1_epi8(-128));
                if (add)
                    r = _mm_add_epi8(r, _mm_maskz_loadu_epi8(some, c + 16 * v));
                _mm_mask_storeu_epi8(c + 16 * v, some, r);
            }
        }
    }
}

// A row of tiles, as wide as the block of B, whose panels are panelStep apart.
template <size_t MR>
void int8Kernel(size_t kc, size_t nc, const uint8_t *a, size_t lda, const uint8_t *packedB, size_t panelStep,
                uint8_t *c, size_t ldc, const Flips &flips, size_t firstRow, bool add, LineQueue &ahead) {
    RowFlips rowFlips[MR];
    for (size_t i = 0; i < MR; ++i)
        rowFlips[i] = flips.row(firstRow + i);
    size_t j = 0, w = 0;
    for (; j + I8_NR <= nc; j += I8_NR, ++w)
        int8TileKernel<MR, 4>(kc, a, lda, packedB + w * panelStep, c + j, ldc, ~uint64_t(0), rowFlips, w, add,
                              ahead.take(kc / 4));
    if (j == nc)
        return;
    withConstant<4>(int8Vectors(nc - j), [&]<size_t NV>(Constant<NV>) __attribute__((target(TARGET_ISA))) {
        int8TileKernel<MR, NV>(kc, a, lda, packedB + w * panelStep, c + j, ldc, firstBytes(nc - j), rowFlips, w, add,
                               ahead.take(kc / 4));
    });
}

using Int8Kernel = void (*)(size_t, size_t, const uint8_t *, size_t, const uint8_t *, size_t, uint8_t *, size_t,
                            const Flips &, size_t, bool, LineQueue &);
template <size_t... I> constexpr std::array<Int8Kernel, I8_MR> int8KernelTable(std::index_sequence<I...>) {
    return {int8Kernel<I + 1>...};
}
inline constexpr auto INT8_KERNELS = int8KernelTable(std::make_index_sequence<I8_MR>{});

// Transposes up to 16 x 16 bytes. Masks keep it inside source and destination.
inline void transposeBytes16(const uint8_t *src, size_t stride, size_t rows, size_t cols, uint8_t *dst,
                             size_t dstStride) {
    __m128i r[16], t[16];
    const __mmask16 columns = __mmask16(0xFFFFu >> (16 - cols));
    for (size_t i = 0; i < 16; ++i)
        r[i] = i < rows ? _mm_maskz_loadu_epi8(columns, src + i * stride) : _mm_setzero_si128();
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        t[2 * i] = _mm_unpacklo_epi8(r[i], r[i + 8]);
        t[2 * i + 1] = _mm_unpackhi_epi8(r[i], r[i + 8]);
    }
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        r[2 * i] = _mm_unpacklo_epi8(t[i], t[i + 8]);
        r[2 * i + 1] = _mm_unpackhi_epi8(t[i], t[i + 8]);
    }
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        t[2 * i] = _mm_unpacklo_epi8(r[i], r[i + 8]);
        t[2 * i + 1] = _mm_unpackhi_epi8(r[i], r[i + 8]);
    }
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        r[2 * i] = _mm_unpacklo_epi8(t[i], t[i + 8]);
        r[2 * i + 1] = _mm_unpackhi_epi8(t[i], t[i + 8]);
    }
    for (size_t i = 0; i < cols; ++i)
        _mm_mask_storeu_epi8(dst + i * dstStride, __mmask16(0xFFFFu >> (16 - rows)), r[i]);
}

inline void transposeBytes(const uint8_t *src, size_t stride, size_t rows, size_t cols, uint8_t *dst,
                           size_t dstStride) {
    for (size_t i = 0; i < rows; i += 16)
        for (size_t j = 0; j < cols; j += 16)
            transposeBytes16(src + i * stride + j, stride, std::min<size_t>(16, rows - i),
                             std::min<size_t>(16, cols - j), dst + j * dstStride + i, dstStride);
}

// The same for up to 64 x 16 bytes, four tiles in the four lanes of a vector, with a quarter of the
// shuffles. For packing. To copy large operands it is 1 to 2% slower, because 64 rows are more
// streams than the hardware prefetcher follows.
inline void transposeBytes64(const uint8_t *src, size_t stride, size_t rows, size_t cols, uint8_t *dst,
                             size_t dstStride) {
    __m512i r[16], t[16];
    const __mmask16 columns = __mmask16(0xFFFFu >> (16 - cols));
    // Row i + 16 * lane goes to that lane.
    const auto gather = [&](const auto &row) __attribute__((always_inline, target(TARGET_ISA))) {
#pragma GCC unroll 16
        for (size_t i = 0; i < 16; ++i) {
            __m512i x = _mm512_castsi128_si512(row(i));
            x = _mm512_inserti32x4(x, row(i + 16), 1);
            x = _mm512_inserti32x4(x, row(i + 32), 2);
            r[i] = _mm512_inserti32x4(x, row(i + 48), 3);
        }
    };
    // Inserting from memory takes no shuffle, but it cannot be masked.
    if (rows == 64 && cols == 16)
        gather([&](size_t i) __attribute__((always_inline, target(TARGET_ISA))) {
            return _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i * stride));
        });
    else
        gather([&](size_t i) __attribute__((always_inline, target(TARGET_ISA))) {
            return i < rows ? _mm_maskz_loadu_epi8(columns, src + i * stride) : _mm_setzero_si128();
        });
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        t[2 * i] = _mm512_unpacklo_epi8(r[i], r[i + 8]);
        t[2 * i + 1] = _mm512_unpackhi_epi8(r[i], r[i + 8]);
    }
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        r[2 * i] = _mm512_unpacklo_epi8(t[i], t[i + 8]);
        r[2 * i + 1] = _mm512_unpackhi_epi8(t[i], t[i + 8]);
    }
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        t[2 * i] = _mm512_unpacklo_epi8(r[i], r[i + 8]);
        t[2 * i + 1] = _mm512_unpackhi_epi8(r[i], r[i + 8]);
    }
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        r[2 * i] = _mm512_unpacklo_epi8(t[i], t[i + 8]);
        r[2 * i + 1] = _mm512_unpackhi_epi8(t[i], t[i + 8]);
    }
    const __mmask64 written = firstBytes(rows);
    for (size_t i = 0; i < cols; ++i)
        _mm512_mask_storeu_epi8(dst + i * dstStride, written, r[i]);
}

// Interleaves the 16 bytes of lane v of four rows, for a narrow panel.
inline __m512i interleaveLane(const __m512i (&r)[4], int v) {
    const auto lane = [v](__m512i x) __attribute__((target("avx512f"))) {
        return _mm512_castsi512_si128(_mm512_maskz_compress_epi64(__mmask8(3 << (2 * v)), x));
    };
    const __m128i x0 = lane(r[0]), x1 = lane(r[1]), x2 = lane(r[2]), x3 = lane(r[3]);
    const __m128i a = _mm_unpacklo_epi8(x0, x1), b = _mm_unpackhi_epi8(x0, x1);
    const __m128i c = _mm_unpacklo_epi8(x2, x3), d = _mm_unpackhi_epi8(x2, x3);
    __m512i y = _mm512_castsi128_si512(_mm_unpacklo_epi16(a, c));
    y = _mm512_inserti32x4(y, _mm_unpackhi_epi16(a, c), 1);
    y = _mm512_inserti32x4(y, _mm_unpacklo_epi16(b, d), 2);
    return _mm512_inserti32x4(y, _mm_unpackhi_epi16(b, d), 3);
}

// The bits of x where mask is set, else those of y.
[[gnu::always_inline]] inline __m512i choose(__m512i mask, __m512i x, __m512i y) {
    return _mm512_ternarylogic_epi32(mask, x, y, 0xCA);
}

// Splits 8 rows of B in place. Returns the flags: bit q of a byte is that of row q.
[[gnu::always_inline]] inline __m512i splitRows(__m512i (&r)[8]) {
    const __m512i top1 = _mm512_set1_epi8(-128), top2 = _mm512_set1_epi8(-64), top4 = _mm512_set1_epi8(-16);
    __m512i f[8];
#pragma GCC unroll 8
    for (size_t q = 0; q < 8; ++q) {
        // Bit 7 of b' repeats its bit 6. So f is the difference of the two.
        const __m512i twice = _mm512_add_epi8(r[q], r[q]);
        f[q] = _mm512_xor_si512(r[q], twice);
        r[q] = choose(top1, twice, r[q]);
    }
#pragma GCC unroll 4
    for (size_t q = 0; q < 8; q += 2)
        f[q + 1] = choose(top1, f[q + 1], _mm512_srli_epi16(f[q], 1));
#pragma GCC unroll 2
    for (size_t q = 1; q < 8; q += 4)
        f[q + 2] = choose(top2, f[q + 2], _mm512_srli_epi16(f[q], 2));
    return choose(top4, f[7], _mm512_srli_epi16(f[3], 4));
}

// Stores depth <= 8 split rows of a panel, the first of which is row p.
[[gnu::always_inline]] inline void storeSplit(__m512i (&r)[8], size_t p, size_t depth, size_t vectors, uint8_t *panel,
                                              uint8_t *flags) {
    _mm512_store_si512(flags + p / 8 * 64, splitRows(r));
    uint8_t *out = panel + p * 16 * vectors;
    for (size_t q = 0; q < depth; q += 4, out += 64 * vectors) {
        __m512i four[4] = {r[q], r[q + 1], r[q + 2], r[q + 3]};
        if (vectors == 4) {
            transposeBytesInLanes(four);
#pragma GCC unroll 4
            for (size_t v = 0; v < 4; ++v)
                _mm512_store_si512(out + v * 64, four[v]);
        } else {
            for (size_t v = 0; v < vectors; ++v)
                _mm512_store_si512(out + v * 64, interleaveLane(four, int(v)));
        }
    }
}

// Packs kc x nc of op(B) into panels of 64 columns, panelStep apart, and the
// flags into panels flagStep apart. Rows are padded with zeros to a multiple of 4.
inline void packInt8Block(const Problem<uint8_t> &pr, size_t p0, size_t kc, size_t jc, size_t nc, uint8_t *packedB,
                          size_t panelStep, uint8_t *flags, size_t flagStep) {
    __m512i r[8];
    if (!pr.transB) {
        // Along the rows of B, see packBlock.
        for (size_t p = 0; p < kc; p += 8) {
            const size_t depth = std::min<size_t>(8, kc - p);
            for (size_t j = 0, w = 0; j < nc; j += I8_NR, ++w) {
                const size_t cols = std::min(I8_NR, nc - j);
                const __mmask64 columns = firstBytes(cols);
#pragma GCC unroll 8
                for (size_t q = 0; q < 8; ++q) {
                    const uint8_t *row = pr.b(p0 + p + q, jc + j);
                    r[q] = q < depth ? _mm512_maskz_loadu_epi8(columns, row) : _mm512_setzero_si512();
                    _mm_prefetch(reinterpret_cast<const char *>(row + 8 * pr.ldb), _MM_HINT_T0);
                }
                storeSplit(r, p, depth, int8Vectors(cols), packedB + w * panelStep, flags + w * flagStep);
            }
        }
        return;
    }
    alignas(64) uint8_t rows[16][64];
    for (size_t j = 0, w = 0; j < nc; j += I8_NR, ++w) {
        const size_t cols = std::min(I8_NR, nc - j);
        for (size_t p = 0; p < kc; p += 16) {
            // Rows of zeros beyond the end, but whatever was there before in
            // columns beyond the end.
            transposeBytes64(pr.b(p0 + p, jc + j), pr.ldb, cols, std::min<size_t>(16, kc - p), rows[0], 64);
            for (size_t half = 0; half < 16 && p + half < kc; half += 8) {
                const size_t depth = std::min<size_t>(8, kc - p - half);
#pragma GCC unroll 8
                for (size_t q = 0; q < 8; ++q)
                    r[q] =
                        q < depth ? _mm512_maskz_loadu_epi8(firstBytes(cols), rows[half + q]) : _mm512_setzero_si512();
                storeSplit(r, p + half, depth, int8Vectors(cols), packedB + w * panelStep, flags + w * flagStep);
            }
        }
    }
}

// Prepares the low bits of up to FLIP_ROWS rows of A for the product with the
// flags. For 4 inner indices and 8 rows, a column of B has only 16 possible
// results. This tabulates them, a byte each: entry x is the sum, modulo 2, of the
// inner indices given by the bits of x. Such a table fits a byte shuffle, which
// looks up 64 columns at once.
//
// 64 inner indices of 8 rows make 16 tables in 4 vectors, in the order in which
// they come out of the shuffles: that of indices 4 g to 4 g + 3 is lane g / 4 of
// vector g % 4.
constexpr size_t FLIP_TABLES = 4 * 64, FLIP_BLOCK = FLIP_ROWS / 8 * FLIP_TABLES;
constexpr size_t flipTableOf(size_t g) { return g % 4 * 64 + g / 4 % 4 * 16; }

inline void tabulateLowBits(const uint8_t *a, size_t lda, size_t rows, size_t kc, uint8_t *tables) {
    // Shuffles that pick, for entry x, the sum of the lower or the higher two bits
    // of x: nothing, one byte, the other, or their sum. first[1] and last[1] are for
    // the second group in a lane.
    const __m512i first[2] = {
        _mm512_broadcast_i32x4(_mm_setr_epi8(-1, 0, 1, 8, -1, 0, 1, 8, -1, 0, 1, 8, -1, 0, 1, 8)),
        _mm512_broadcast_i32x4(_mm_setr_epi8(-1, 4, 5, 12, -1, 4, 5, 12, -1, 4, 5, 12, -1, 4, 5, 12))};
    const __m512i last[2] = {
        _mm512_broadcast_i32x4(_mm_setr_epi8(-1, -1, -1, -1, 2, 2, 2, 2, 3, 3, 3, 3, 10, 10, 10, 10)),
        _mm512_broadcast_i32x4(_mm_setr_epi8(-1, -1, -1, -1, 6, 6, 6, 6, 7, 7, 7, 7, 14, 14, 14, 14))};
    const __m512i one = _mm512_set1_epi8(1);
    for (size_t p = 0; p < kc; p += 64, tables += FLIP_BLOCK) {
        const __mmask64 valid = firstBytes(std::min<size_t>(64, kc - p));
        for (size_t i = 0; i < rows; i += 8) {
            // Byte q: the low bits of 8 rows at inner index p + q.
            __m512i bits = _mm512_setzero_si512();
            for (size_t x = std::min<size_t>(8, rows - i); x-- > 0;)
                bits = _mm512_ternarylogic_epi32(_mm512_add_epi8(bits, bits),
                                                 _mm512_maskz_loadu_epi8(valid, a + (i + x) * lda + p), one, 0xF8);
            // The sums of the first two and the last two of every four indices, in
            // the lower byte of each pair. Then two groups of four and their sums
            // share a lane.
            const __m512i sums = _mm512_xor_si512(bits, _mm512_srli_epi16(bits, 8));
            const __m512i groups[2] = {_mm512_unpacklo_epi64(bits, sums), _mm512_unpackhi_epi64(bits, sums)};
#pragma GCC unroll 4
            for (size_t g = 0; g < 4; ++g)
                _mm512_store_si512(tables + i / 8 * FLIP_TABLES + g * 64,
                                   _mm512_xor_si512(_mm512_shuffle_epi8(groups[g / 2], first[g % 2]),
                                                    _mm512_shuffle_epi8(groups[g / 2], last[g % 2])));
        }
    }
}

// The flips of EIGHTS times 8 rows and one panel, from the tables of those rows
// and the flags of the panel: groups vectors, each for 8 inner indices. Adds them
// to those of earlier inner indices if more is set.
template <size_t EIGHTS>
void lookUpFlips(size_t groups, const uint8_t *tables, const uint8_t *flags, uint8_t *flips, size_t skip, bool more) {
    const __m512i low = _mm512_set1_epi8(15);
    __m512i sums[EIGHTS];
#pragma GCC unroll 8
    for (size_t e = 0; e < EIGHTS; ++e)
        sums[e] = more ? _mm512_load_si512(flips + e * skip) : _mm512_setzero_si512();
    for (size_t g = 0; g < groups; ++g, flags += 64) {
        const __m512i both = _mm512_load_si512(flags);
        const __m512i firstFour = _mm512_and_si512(both, low);
        const __m512i lastFour = _mm512_and_si512(_mm512_srli_epi16(both, 4), low);
        const uint8_t *table = tables + g / 8 * FLIP_BLOCK + flipTableOf(2 * g);
#pragma GCC unroll 8
        for (size_t e = 0; e < EIGHTS; ++e) {
            const auto lookUp = [&](size_t odd, __m512i index) __attribute__((always_inline, target(TARGET_ISA))) {
                const auto *entries = reinterpret_cast<const __m128i *>(table + e * FLIP_TABLES + odd * 64);
                return _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_load_si128(entries)), index);
            };
            sums[e] = _mm512_ternarylogic_epi32(sums[e], lookUp(0, firstFour), lookUp(1, lastFour), 0x96);
        }
    }
#pragma GCC unroll 8
    for (size_t e = 0; e < EIGHTS; ++e)
        _mm512_store_si512(flips + e * skip, sums[e]);
}

struct Int8Scratch {
    CopiedRows a;
    Scratch b, flags, tables, flips;
    LineQueue ahead;
};

// Computes columns [j0, j1) of C on the calling thread, for the rows that share gives it.
inline void int8Tile(const Problem<uint8_t> &pr, RowShare &share, size_t j0, size_t j1) {
    static constinit thread_local Int8Scratch scratch;
    static const size_t MC = explore("GEMM_MC", 1008), KC = explore("GEMM_KC", 1024), NC = explore("GEMM_NC", 640);
    static const size_t AHEAD = explore("GEMM_AHEAD", 3);
    static const size_t FEW = explore("GEMM_FEW", 96), KCF = explore("GEMM_KCF", 256), NCF = explore("GEMM_NCF", 1024);
    const size_t M = share.mostRows(), N = j1 - j0;
    // With few rows, loading B takes a large part of the time. Then the next
    // block moves into L2 during the current one, and both have to fit.
    const bool few = M <= FEW;
    const size_t mcMax = evenPart(M, MC);
    const size_t ncMax = roundUp(evenPart(N, few ? NCF : NC), I8_NR);
    // A narrow B can be deeper, see winogradTile.
    const size_t depth = few ? divide(KCF * NCF, std::min(ncMax, NCF)) : divide(KC * NC, std::min(ncMax, NC));
    const size_t kcMax = roundUp(evenPart(pr.K, depth), 8);
    uint8_t *packedB = scratch.b.get<uint8_t>(ncMax * kcMax), *flags = scratch.flags.get<uint8_t>(ncMax * kcMax / 8);
    uint8_t *tables = scratch.tables.get<uint8_t>(divUp(kcMax, 64) * FLIP_BLOCK);
    const Flips flips{scratch.flips.get<uint8_t>(2 * FLIP_ROWS / 8 * ncMax), ncMax};
    LineQueue &ahead = scratch.ahead;
    ahead.begin(pr.bytes(M, N), packedB, kcMax / 4);

    const size_t blocksOfB = divUp(N, ncMax);
    // The flips are computed for eight rows at a time.
    share.plan<uint8_t>(mcMax, divUp(pr.K, kcMax) * blocksOfB, kcMax * ncMax, 24);
    if (pr.transA)
        scratch.a.begin<uint8_t>(share, roundUp(kcMax, 16) + 64);

    // Rows of the next block of B to fetch during a row of tiles.
    const size_t nextRows = few && !pr.transB ? divUp(kcMax, divUp(mcMax, I8_MR)) : 0;
    size_t step = 0;
    for (size_t ic = share.firstRow(), rowBlock = 0; rowBlock < divUp(M, mcMax); ++rowBlock, ic += mcMax)
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0), groups = divUp(kc, 8), panelStep = I8_NR * roundUp(kc, 4);
            for (size_t jc = j0; jc < j1; jc += ncMax, ++step) {
                if (!share.worthPacking(step))
                    continue;
                const size_t nc = std::min(ncMax, j1 - jc), panels = divUp(nc, I8_NR);
                const bool lastBlock = jc + ncMax >= j1;
                // Rows of tiles so far, in this block of B.
                size_t r = 0;
                while (const Rows rows = share.take(step)) {
                    if (r == 0)
                        packInt8Block(pr, p0, kc, jc, nc, packedB, panelStep, flags, 64 * groups);
                    const size_t mc = rows.count(), rowPanels = divUp(mc, I8_MR);
                    const EvenCut heights(mc, rowPanels);
                    const uint8_t *a = pr.a(rows.begin, p0);
                    size_t lda = pr.lda;
                    if (pr.transA) {
                        lda = scratch.a.skip();
                        a = scratch.a.get<uint8_t>(share, rows, step / blocksOfB,
                                                   [&](size_t row, size_t count, uint8_t *to)
                                                       __attribute__((target(TARGET_ISA))) {
                                                           transposeBytes(pr.a(row, p0), pr.lda, kc, count, to, lda);
                                                       });
                    }

                    // Adds the flips of the next rows.
                    size_t flipped = 0;
                    const auto flipMore = [&]() __attribute__((target(TARGET_ISA))) {
                        const size_t rows = std::min(FLIP_ROWS, mc - flipped);
                        static const size_t CHUNK = explore("GEMM_FLIPK", 512);
                        // The tables stay in L1 this way.
                        for (size_t p = 0; p < kc; p += CHUNK) {
                            const size_t depth = std::min(CHUNK, kc - p);
                            tabulateLowBits(a + flipped * lda + p, lda, rows, depth, tables);
                            withConstant<FLIP_ROWS / 8>(
                                divUp(rows, 8), [&]<size_t E>(Constant<E>) __attribute__((target(TARGET_ISA))) {
                                    for (size_t w = 0; w < panels; ++w)
                                        lookUpFlips<E>(divUp(depth, 8), tables, flags + w * 64 * groups + p * 8,
                                                       flips.eightRows(flipped) + w * 64, flips.skip, p != 0);
                                });
                        }
                        flipped += rows;
                    };

                    // The rows after a chunk are most likely the next chunk.
                    const bool goesOn = share.shared() && !pr.transA && share.owns(rows) &&
                                        rows.end + FLIP_ROWS + I8_MR <= share.lastRow();
                    for (size_t panel = 0, i = 0; panel < rowPanels; ++panel, ++r) {
                        const size_t mr = heights[panel];
                        ahead.restart(I8_MR * ((kc + nc) / CACHE_LINE + 2) + nextRows * (ncMax / CACHE_LINE + 1),
                                      kc / 4);
                        const bool lastPanel = panel + 1 == rowPanels && !goesOn;
                        // The flips need rows of A earlier than the kernel does.
                        const size_t early = i + FLIP_ROWS;
                        if ((AHEAD & 1) && (early < mc || goesOn))
                            ahead.addRows(a + early * lda, lda, goesOn ? mr : std::min(mr, mc - early), kc);
                        else if ((AHEAD & 1) && mc > FLIP_ROWS && !lastBlock)
                            ahead.addRows(a + (early - mc) * lda, lda, std::min(mr, 2 * mc - early), kc);
                        const size_t next = lastPanel ? 0 : i + mr;
                        if ((AHEAD & 2) && !(lastPanel && lastBlock))
                            ahead.addRows(lastPanel ? pr.c(ic, jc + ncMax) : pr.c(rows.begin + next, jc), pr.ldc,
                                          goesOn ? I8_MR : std::min(I8_MR, mc - next), nc);
                        if (nextRows) {
                            const size_t p = (lastBlock ? p0 + kcMax : p0) + r * nextRows;
                            if (p < pr.K)
                                ahead.addRows(pr.b(p, lastBlock ? j0 : jc + ncMax), pr.ldb, nextRows, ncMax);
                        }
                        ahead.finish(kc / 4);
                        if (i + mr > flipped)
                            flipMore();
                        INT8_KERNELS[mr - 1](kc, nc, a + i * lda, lda, packedB, panelStep, pr.c(rows.begin + i, jc),
                                             pr.ldc, flips, i, p0 != 0, ahead);
                        i += mr;
                    }
                    share.finish(rows);
                }
            }
        }
}
