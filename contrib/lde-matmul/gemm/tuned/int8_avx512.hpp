// 8-bit integer GEMM modulo 256. Included by avx512.hpp inside its namespace and
// target region.
//
// vpmaddubsw multiplies 64 pairs of bytes and adds neighbours to 16 bits. That
// is twice what 16-bit multiplication gets done, but the sum of two products
// saturates once it leaves the 16-bit range, which full-range operands do. The
// low 8 bits are then wrong. So B is split where needed:
//
//   b = b' + 128 f   with b' in [-64, 63] and f in {0, 1}   (modulo 256)
//
// a * b' never saturates for a in [0, 255], and since only the low 8 bits
// matter, a * 128 f is 128 if both f and the lowest bit of a are set, else 0.
// What is left to add is 128 * parity(lowBits(A) * F), a product of bit
// matrices, which costs a few percent of the byte product.

constexpr size_t I8_MR = 6, I8_NR = 64;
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
    const __m512i low = _mm512_ternarylogic_epi32(lowest, _mm512_madd_epi16(sums[0], once),
                                                  _mm512_madd_epi16(sums[1], up), 0xCA);
    const __m512i high = _mm512_ternarylogic_epi32(lowest, _mm512_madd_epi16(sums[2], once),
                                                   _mm512_madd_epi16(sums[3], up), 0xCA);
    return _mm512_mask_blend_epi16(ODD_WORDS, low, _mm512_slli_epi32(high, 16));
}

// acc += x * y for four consecutive inner indices, x being one row of A.
template <size_t NV>
[[gnu::always_inline]] inline void int8Row(__m512i x, const __m512i (&y)[NV], __m512i (&acc)[NV]) {
#pragma GCC unroll 4
    for (size_t v = 0; v < NV; ++v)
        acc[v] = _mm512_add_epi16(acc[v], _mm512_maddubs_epi16(x, y[v]));
}

// C[MR x 16 NV] = A[MR x kc] * B[kc x 16 NV], or += if add is set. A is read in
// place. Panels of four vectors have their columns interleaved as described for
// transposeBytesInLanes; in narrower ones, vector v holds columns 16 v to 16 v + 15.
// Bit j of flips[i] tells whether column j of row i needs 128 added. Fetches
// kc / 4 lines of ahead.
template <size_t MR, size_t NV>
[[gnu::always_inline]] inline void int8TileKernel(size_t kc, const uint8_t *a, size_t lda, const uint8_t *b, uint8_t *c, size_t ldc, __mmask64 columns,
                const uint64_t *flips, size_t flipStride, bool add, const char *const *ahead) {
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
            uint32_t four = 0;
            std::memcpy(&four, a + i * lda, kc);
            int8Row(_mm512_set1_epi32(static_cast<int>(four)), y, acc[i]);
        }
    }

    // Unrolled, or the accumulators would live in memory to be indexed by row,
    // and the loop above would store them in every step.
#pragma GCC unroll 8
    for (size_t i = 0; i < MR; ++i, c += ldc) {
        const uint64_t flip = flips ? flips[i * flipStride] : 0;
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

constexpr uint64_t firstBytes(size_t n) { return ~uint64_t(0) >> (64 - n); }

constexpr size_t int8Vectors(size_t cols) { return cols > 48 ? 4 : divUp(cols, 16); }

// A row of tiles, as wide as the block of B, whose panels are panelStep apart.
// flips has a word per tile, or is null.
template <size_t MR>
void int8Kernel(size_t kc, size_t nc, const uint8_t *a, size_t lda, const uint8_t *packedB, size_t panelStep,
                uint8_t *c, size_t ldc, const uint64_t *flips, size_t flipStride, bool add, LineQueue &ahead) {
    size_t j = 0, w = 0;
    for (; j + I8_NR <= nc; j += I8_NR, ++w)
        int8TileKernel<MR, 4>(kc, a, lda, packedB + w * panelStep, c + j, ldc, ~uint64_t(0),
                              flips ? flips + w : nullptr, flipStride, add, ahead.take(kc / 4));
    if (j == nc)
        return;
    withConstant<4>(int8Vectors(nc - j), [&]<size_t NV>(Constant<NV>) __attribute__((target(TARGET_ISA))) {
        int8TileKernel<MR, NV>(kc, a, lda, packedB + w * panelStep, c + j, ldc, firstBytes(nc - j),
                               flips ? flips + w : nullptr, flipStride, add, ahead.take(kc / 4));
    });
}

using Int8Kernel = void (*)(size_t, size_t, const uint8_t *, size_t, const uint8_t *, size_t, uint8_t *, size_t,
                            const uint64_t *, size_t, bool, LineQueue &);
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

// The smallest and largest signed byte seen, per lane.
struct ByteRange {
    __m512i low, high;

    // Written out, because an implicit one is not compiled for AVX-512.
    ByteRange() : low(_mm512_setzero_si512()), high(_mm512_setzero_si512()) {}

    [[gnu::always_inline]] void include(__m512i x) {
        low = _mm512_min_epi8(low, x);
        high = _mm512_max_epi8(high, x);
    }
    // -128 stays 128 when read as unsigned.
    unsigned largestMagnitude() const {
        return _mm512_reduce_max_epu32(_mm512_cvtepu8_epi32(maxOfQuarters(
            _mm512_max_epu8(_mm512_sub_epi8(_mm512_setzero_si512(), low), high))));
    }
    static __m128i maxOfQuarters(__m512i x) {
        const __m256i half = _mm256_max_epu8(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64(x, 1));
        return _mm_max_epu8(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
    }
};

// Packs kc x cols of op(B) into one panel, without splitting anything yet.
inline void packInt8Panel(const Problem<uint8_t> &pr, size_t p0, size_t kc, size_t j, size_t cols, uint8_t *dst,
                          ByteRange &range) {
    const __mmask64 columns = firstBytes(cols);
    const size_t vectors = int8Vectors(cols);
    alignas(64) uint8_t transposed[16][64];
    for (size_t p = 0; p < kc; p += 4, dst += 64 * vectors) {
        __m512i r[4];
        if (!pr.transB) {
            for (size_t q = 0; q < 4; ++q)
                r[q] = p + q < kc ? _mm512_maskz_loadu_epi8(columns, pr.b(p0 + p + q, j)) : _mm512_setzero_si512();
        } else {
            // Sixteen rows at a time, which is what the transpose works in.
            if (p % 16 == 0)
                transposeBytes(pr.b(p0 + p, j), pr.ldb, cols, std::min<size_t>(16, kc - p), transposed[0], 64);
            for (size_t q = 0; q < 4; ++q)
                r[q] = p + q < kc ? _mm512_maskz_loadu_epi8(columns, transposed[(p + q) % 16])
                                  : _mm512_setzero_si512();
        }
        for (size_t q = 0; q < 4; ++q)
            range.include(r[q]);
        if (vectors == 4) {
            transposeBytesInLanes(r);
            for (size_t v = 0; v < 4; ++v)
                _mm512_store_si512(dst + v * 64, r[v]);
        } else {
            for (size_t v = 0; v < vectors; ++v)
                _mm512_store_si512(dst + v * 64, interleaveLane(r, int(v)));
        }
    }
}

// The largest of rows x cols unsigned bytes.
inline unsigned largestByte(const uint8_t *x, size_t stride, size_t rows, size_t cols) {
    __m512i top = _mm512_setzero_si512();
    for (size_t i = 0; i < rows; ++i, x += stride) {
        size_t p = 0;
        for (; p + 64 <= cols; p += 64)
            top = _mm512_max_epu8(top, _mm512_loadu_si512(x + p));
        if (p < cols)
            top = _mm512_max_epu8(top, _mm512_maskz_loadu_epi8(firstBytes(cols - p), x + p));
    }
    return _mm512_reduce_max_epu32(_mm512_cvtepu8_epi32(ByteRange::maxOfQuarters(top)));
}

// Splits a packed panel in place and returns the flags by row and column.
inline void splitPanel(uint8_t *b, size_t kc, size_t vectors, uint64_t *flags, size_t flagStride) {
    for (size_t p = 0; p < kc; p += 4, b += 64 * vectors) {
        __m512i flagBytes[4];
        for (size_t v = 0; v < vectors; ++v) {
            const __m512i x = _mm512_load_si512(b + v * 64);
            // Bit 7 of b' repeats its bit 6, so f is the difference of the two.
            flagBytes[v] = _mm512_xor_si512(x, _mm512_add_epi8(x, x));
            const __m512i low = _mm512_and_si512(x, _mm512_set1_epi8(0x7F)), sign = _mm512_set1_epi8(0x40);
            _mm512_store_si512(b + v * 64, _mm512_sub_epi8(_mm512_xor_si512(low, sign), sign));
        }
        if (vectors == 4) {
            transposeBytesInLanes(flagBytes);
            for (size_t q = 0; q < 4; ++q)
                flags[(p + q) * flagStride] = _mm512_movepi8_mask(flagBytes[q]);
        } else {
            uint64_t words[4] = {};
            for (size_t v = 0; v < vectors; ++v) {
                const uint64_t bits = _mm512_movepi8_mask(flagBytes[v]);
                for (size_t q = 0; q < 4; ++q)
                    words[q] |= _pext_u64(bits, 0x1111111111111111u << q) << (16 * v);
            }
            for (size_t q = 0; q < 4; ++q)
                flags[(p + q) * flagStride] = words[q];
        }
    }
}

// Transposes the 16 x 16 bytes in every 128-bit lane.
inline void transposeBytesInWideLanes(__m512i (&r)[16]) {
    __m512i t[16];
#pragma GCC unroll 2
    for (int round = 0; round < 2; ++round) {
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
    }
}

// flips = lowBits * flags modulo 2: rows x (64 words) bits from rows x kc and
// kc x (64 words) bits. lowBits comes transposed: byte q * rowSkip + i holds the
// bits of row i for the inner indices 8q to 8q + 7. flags has a row of words per
// inner index, and zero rows up to a multiple of 4.
//
// For four inner indices and eight columns, a row of A has only 16 possible
// results. They fit one byte shuffle, which looks them up for 64 rows at once.
inline void multiplyBits(const uint8_t *lowBits, size_t rowSkip, size_t rows, size_t kc, const uint64_t *flags,
                         size_t words, uint64_t *flips, Scratch &scratch) {
    // As many groups of four at a time as leave their tables in L1. Then results
    // go to memory only once per batch.
    constexpr size_t BATCH = 16;
    const size_t bytes = 8 * words, wide = roundUp(bytes, 64), groups = divUp(kc, 4);
    uint8_t *tables = scratch.get<uint8_t>(BATCH * 16 * wide + wide * rowSkip + 64);
    uint8_t *results = tables + BATCH * 16 * wide;
    std::fill_n(results, bytes * rowSkip, 0);

    for (size_t first = 0; first < groups; first += BATCH) {
        const size_t batch = std::min(BATCH, groups - first);
        for (size_t g = 0; g < batch; ++g)
            for (size_t c = 0; c < wide; c += 64) {
                const __mmask64 valid = firstBytes(std::min<size_t>(64, bytes - c));
                __m512i sums[16];
                sums[0] = _mm512_setzero_si512();
                for (size_t bit = 0; bit < 4; ++bit) {
                    const __m512i row = _mm512_maskz_loadu_epi8(
                        valid, reinterpret_cast<const uint8_t *>(flags + (4 * (first + g) + bit) * words) + c);
                    for (size_t x = 0; x < size_t(1) << bit; ++x)
                        sums[x | size_t(1) << bit] = _mm512_xor_si512(sums[x], row);
                }
                transposeBytesInWideLanes(sums);
                // The table of byte column c + 16 l + x is now lane l of vector x.
                for (size_t x = 0; x < 16; ++x)
                    _mm512_store_si512(tables + (g * wide + c) * 16 + x * 64, sums[x]);
            }
        for (size_t c = 0; c < bytes; ++c) {
            const uint8_t *table = tables + c / 64 * 64 * 16 + c % 16 * 64 + c % 64 / 16 * 16;
            for (size_t i = 0; i < rows; i += 64) {
                __m512i sum = _mm512_load_si512(results + c * rowSkip + i);
                for (size_t g = 0; g < batch; ++g) {
                    const __m512i pair = _mm512_load_si512(lowBits + (first + g) / 2 * rowSkip + i);
                    const __m512i index = _mm512_and_si512((first + g) % 2 ? _mm512_srli_epi16(pair, 4) : pair,
                                                           _mm512_set1_epi8(15));
                    const __m512i lookup = _mm512_broadcast_i32x4(
                        _mm_load_si128(reinterpret_cast<const __m128i *>(table + g * wide * 16)));
                    sum = _mm512_xor_si512(sum, _mm512_shuffle_epi8(lookup, index));
                }
                _mm512_store_si512(results + c * rowSkip + i, sum);
            }
        }
    }
    transposeBytes(results, rowSkip, bytes, rows, reinterpret_cast<uint8_t *>(flips), bytes);
}

// The lowest bit of every byte, 64 to a word.
inline void collectLowBits(const uint8_t *a, size_t lda, size_t rows, size_t kc, uint8_t *bits, size_t skip) {
    for (size_t i = 0; i < rows; ++i)
        for (size_t p = 0; p < kc; p += 64) {
            const __m512i x = _mm512_maskz_loadu_epi8(firstBytes(std::min<size_t>(64, kc - p)), a + i * lda + p);
            const uint64_t word = _mm512_movepi8_mask(_mm512_slli_epi16(x, 7));
            std::memcpy(bits + i * skip + p / 8, &word, 8);
        }
}

struct Int8Scratch {
    Scratch a, b, lowBits, flags, flips, table;
    LineQueue ahead;
};

// Computes rows [i0, i1) and columns [j0, j1) of C on the calling thread.
inline void int8Tile(const Problem<uint8_t> &pr, size_t i0, size_t i1, size_t j0, size_t j1) {
    static thread_local Int8Scratch scratch;
    static const size_t MC = explore("GEMM_MC", 1008), KC = explore("GEMM_KC", 1024), NC = explore("GEMM_NC", 640);
    static const size_t AHEAD = explore("GEMM_AHEAD", 3);
    static const size_t FEW = explore("GEMM_FEW", 96), KCF = explore("GEMM_KCF", 256), NCF = explore("GEMM_NCF", 1024);
    // With few rows, loading B takes a large part of the time. Then the next
    // block moves into L2 during the current one, and both have to fit.
    const bool few = i1 - i0 <= FEW;
    const size_t mcMax = divUp(i1 - i0, divUp(i1 - i0, MC));
    const size_t kcMax = roundUp(divUp(pr.K, divUp(pr.K, few ? KCF : KC)), 8);
    const size_t ncMax = roundUp(divUp(j1 - j0, divUp(j1 - j0, few ? NCF : NC)), I8_NR);
    uint8_t *packedB = scratch.b.get<uint8_t>(ncMax * roundUp(kcMax, 4));

    for (size_t ic = i0; ic < i1; ic += mcMax) {
        const size_t mc = std::min(mcMax, i1 - ic), rowPanels = divUp(mc, I8_MR);
        for (size_t p0 = 0; p0 < pr.K; p0 += kcMax) {
            const size_t kc = std::min(kcMax, pr.K - p0);
            const uint8_t *a = pr.a(ic, p0);
            size_t lda = pr.lda;
            if (pr.transA) {
                lda = roundUp(kcMax, 16) + 64;
                uint8_t *rows = scratch.a.get<uint8_t>(roundUp(mcMax, 16) * lda);
                transposeBytes(a, pr.lda, kc, mc, rows, lda);
                a = rows;
            }
            const size_t lowBitSkip = roundUp(mcMax, 64);

            for (size_t jc = j0; jc < j1; jc += ncMax) {
                const size_t nc = std::min(ncMax, j1 - jc), words = divUp(nc, I8_NR), padded = roundUp(kc, 4);
                const auto vectorsOf = [nc](size_t w) { return int8Vectors(std::min(I8_NR, nc - w * I8_NR)); };
                ByteRange range;
                for (size_t w = 0; w < words; ++w)
                    packInt8Panel(pr, p0, kc, jc + w * I8_NR, std::min(I8_NR, nc - w * I8_NR),
                                  packedB + w * I8_NR * padded, range);
                const unsigned largestB = range.largestMagnitude();

                // Splits B and computes the flips for the rows from first on.
                uint64_t *flips = nullptr;
                size_t firstFlipped = 0;
                const auto startSplitting = [&](size_t first) {
                    const size_t rows = mc - first, skip = divUp(kcMax, 64) * 8, bytes = divUp(kc, 8);
                    uint8_t *lowBits = scratch.lowBits.get<uint8_t>(roundUp(bytes, 16) * lowBitSkip + mcMax * skip);
                    uint8_t *byRow = lowBits + roundUp(bytes, 16) * lowBitSkip;
                    collectLowBits(a + first * lda, lda, rows, kc, byRow, skip);
                    transposeBytes(byRow, skip, rows, bytes, lowBits, lowBitSkip);

                    uint64_t *flags = scratch.flags.get<uint64_t>(padded * words);
                    for (size_t w = 0; w < words; ++w)
                        splitPanel(packedB + w * I8_NR * padded, kc, vectorsOf(w), flags + w, words);
                    flips = scratch.flips.get<uint64_t>(mcMax * words);
                    multiplyBits(lowBits, lowBitSkip, rows, kc, flags, words, flips, scratch.table);
                    firstFlipped = first;
                };

                for (size_t r = 0, i = 0; r < rowPanels; ++r) {
                    const size_t mr = (mc - i) / (rowPanels - r);
                    LineQueue &ahead = scratch.ahead;
                    const size_t nextRows = few && !pr.transB ? divUp(kcMax, rowPanels) : 0;
                    ahead.restart(I8_MR * ((kc + nc) / CACHE_LINE + 2) + nextRows * (ncMax / CACHE_LINE + 1), kc / 4);
                    const bool lastPanel = r + 1 == rowPanels;
                    const size_t next = lastPanel ? 0 : i + mr, rows = std::min(I8_MR, mc - next);
                    if (AHEAD & 1)
                        ahead.addRows(a + next * lda, lda, rows, kc);
                    if ((AHEAD & 2) && !(lastPanel && jc + ncMax >= j1))
                        ahead.addRows(pr.c(ic + next, lastPanel ? jc + ncMax : jc), pr.ldc, rows, nc);
                    if (nextRows) {
                        const bool sameDepth = jc + ncMax < j1;
                        const size_t p = (sameDepth ? p0 : p0 + kcMax) + r * nextRows;
                        if (p < pr.K)
                            ahead.addRows(pr.b(p, sameDepth ? jc + ncMax : j0), pr.ldb, nextRows, ncMax);
                    }
                    ahead.finish(a, kc / 4);
                    // Two products of 255 and 64 still fit 16 bits. With larger
                    // values in B, it depends on these rows of A.
                    if (!flips && largestB > 64 && 2 * largestB * largestByte(a + i * lda, lda, mr, kc) > 32767)
                        startSplitting(i);
                    INT8_KERNELS[mr - 1](kc, nc, a + i * lda, lda, packedB, I8_NR * padded, pr.c(ic + i, jc), pr.ldc,
                                         flips ? flips + (i - firstFlipped) * words : nullptr, words, p0 != 0, ahead);
                    i += mr;
                }
            }
        }
    }
}
