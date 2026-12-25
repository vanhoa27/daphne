// What Strassen's algorithm needs for int8, see strassen.hpp. Included by avx512.hpp inside its
// namespace and target region.
//
// It gains more than for int32 and int64, 16% at 2048 on one core. Blocks with as many elements
// take a quarter of the bytes or less, so they are nearer. The kernel takes any bytes, and
// everything is modulo 256, so sums of blocks need no special care.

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

template <> class StrassenKernel<uint8_t> {
    using T = uint8_t;

    Scratch packed, flagBits, tableBytes, flipBytes, sums;
    T *b = nullptr, *flags = nullptr, *tables = nullptr, *rowsOfB = nullptr;
    Flips flips{};
    size_t kc = 0, width = 0, whole = 0;

    // Of a packed block and its flags, from one panel of 64 columns to the next.
    size_t panelStep() const { return I8_NR * kc; }
    size_t flagStep() const { return 8 * kc; }

  public:
    static constexpr size_t MR = I8_MR, NR = I8_NR;
    // The last panel of a block may have only 16 columns. Flags belong to 8 inner indices.
    static constexpr size_t COLUMN_UNIT = 16, DEPTH_UNIT = 8;
    // A multiple of the rows of a tile and of those that share their flips.
    static constexpr size_t ROWS = 48, CHUNK_UNIT = 24;

    static void transpose(const T *src, size_t stride, size_t rows, size_t columns, T *dst, size_t skip) {
        transposeBytes(src, stride, columns, rows, dst, skip);
    }

    static size_t linesPerTile(size_t depth) { return depth / 4; }

    void begin(size_t mostDepth, size_t mostColumns) {
        const size_t panels = divUp(mostColumns, NR);
        b = packed.get<T>(panels * NR * mostDepth);
        flags = flagBits.get<T>(panels * 8 * mostDepth);
        tables = tableBytes.get<T>(divUp(mostDepth, 64) * FLIP_BLOCK);
        flips = {flipBytes.get<T>(2 * FLIP_ROWS / 8 * panels * NR), panels * NR};
        rowsOfB = sums.get<T>(8 * rowSkipFor<T>(mostColumns));
    }
    void startBlock(size_t depth, size_t columns) {
        kc = depth;
        width = columns;
        whole = width / NR * NR;
    }
    // As above. p and count are multiples of 8.
    void packRows(FormSum<T> form, const SumTerms<T> &sum, size_t p, size_t count, size_t left, size_t right) {
        const size_t skip = rowSkipFor<T>(width);
        const Problem<T> eight{0, 0, 0, nullptr, 0, false, rowsOfB, skip, false, nullptr, 0};
        SumTerms<T> rows = sum;
        for (size_t end = p + count; p < end; p += 8) {
            form(rows, 0, 8, right - left, right - left, 0, rowsOfB + left, skip);
            for (size_t t = 0; t < 4; ++t)
                rows.first[t] += 8 * rows.skip[t];
            if (left < whole)
                packInt8Block(eight, 0, 8, left, std::min(right, whole) - left, b + left / NR * panelStep() + p * NR,
                              panelStep(), flags + left / NR * flagStep() + p * 8, flagStep());
            // The rows of a narrower panel are closer together.
            if (right > whole)
                packInt8Block(eight, 0, 8, whole, width - whole,
                              b + whole / NR * panelStep() + p * 16 * int8Vectors(width - whole), panelStep(),
                              flags + whole / NR * flagStep() + p * 8, flagStep());
        }
    }
    void finishBlock() {}
    void prepareRows(const T *a, size_t skip, size_t rows) {
        // The tables stay in L1 this way.
        constexpr size_t DEPTH = 512;
        for (size_t p = 0; p < kc; p += DEPTH) {
            const size_t depth = std::min(DEPTH, kc - p);
            tabulateLowBits(a + p, skip, rows, depth, tables);
            withConstant<ROWS / 8>(divUp(rows, 8), [&]<size_t E>(Constant<E>) __attribute__((target(TARGET_ISA))) {
                for (size_t w = 0; w < divUp(width, NR); ++w)
                    lookUpFlips<E>(divUp(depth, 8), tables, flags + w * flagStep() + p * 8, flips.eightRows(0) + w * 64,
                                   flips.skip, p != 0);
            });
        }
    }
    void rowOfTiles(const T *a, size_t skip, size_t row, size_t mr, T *c, size_t ldc, bool add,
                    LineQueue &ahead) const {
        INT8_KERNELS[mr - 1](kc, width, a + row * skip, skip, b, panelStep(), c, ldc, flips, row, add, ahead);
    }
};
