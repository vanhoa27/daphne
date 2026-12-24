// Integer GEMM modulo 2^32 and 2^64. Included once per instruction set, inside
// its namespace and target region.
//
// 32-bit multiplication is two uops and 64-bit three, while an addition is one,
// and all compete for the same ports. So the kernels use Winograd's inner
// product (1968), which trades every second multiplication for an addition:
//
//   a0 b0 + a1 b1 = (a0 + b1) (a1 + b0) - a0 a1 - b0 b1
//
// The last two terms belong to one row of A or one column of B and are summed
// up once per block. All of it is exact modulo 2^n. It would not be for floats.

// What the kernel does with the result.
enum class Update { Store, Add };

// C[MR x NR] = A[MR x 2 pairs] * B[2 pairs x NR]. Elements (i, 2q) and
// (i, 2q + 1) of A are adjacent; rowA is the distance between rows, stepA that
// between pairs. Rows 2q and 2q + 1 of B are rowB apart, and pairs stepB.
template <typename T, size_t MR, size_t NV>
void winogradKernel(size_t pairs, const T *a, size_t rowA, size_t stepA, const T *b, size_t rowB, size_t stepB,
                    const T *rowTerms, const T *columnTerms, T *c, size_t ldc, typename Simd<T>::Mask last,
                    Update update) {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr size_t W = S::W;

    V acc[MR][NV];
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i)
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v)
            acc[i][v] = S::zero();

    for (; pairs; --pairs, a += stepA, b += stepB) {
        V even[NV], odd[NV];
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v) {
            even[v] = S::load(b + v * W);
            odd[v] = S::load(b + rowB + v * W);
        }
#pragma GCC unroll 32
        for (size_t i = 0; i < MR; ++i) {
#pragma GCC unroll 8
            for (size_t v = 0; v < NV; ++v) {
                const V s = S::add(odd[v], S::broadcast(a + i * rowA));
                const V t = S::add(even[v], S::broadcast(a + i * rowA + 1));
                acc[i][v] = S::add(acc[i][v], S::mul(s, t));
            }
        }
    }

    V columns[NV];
#pragma GCC unroll 8
    for (size_t v = 0; v < NV; ++v)
        columns[v] = S::load(columnTerms + v * W);
#pragma GCC unroll 32
    for (size_t i = 0; i < MR; ++i, c += ldc) {
        const V row = S::broadcast(rowTerms + i);
#pragma GCC unroll 8
        for (size_t v = 0; v < NV; ++v) {
            V r = S::sub(S::sub(acc[i][v], row), columns[v]);
            if (v + 1 < NV) {
                if (update == Update::Add)
                    r = S::add(r, S::load(c + v * W));
                S::store(c + v * W, r);
            } else {
                if (update == Update::Add)
                    r = S::add(r, S::load(c + v * W, last));
                S::store(c + v * W, r, last);
            }
        }
    }
}
