#ifndef SRC_RUNTIME_LOCAL_KERNELS_SIMD_MULTIPLY_H
#define SRC_RUNTIME_LOCAL_KERNELS_SIMD_MULTIPLY_H

// The two following multiplications are taken and adapted from the amazing `github.com/vectorclass/version2` by Agner
// Fog, licensed under Apatche-2.0

// AVX2 does not have multiply for the data types `(u)int8_t`, `(u)int64_t`
// AVX512 does not have a multiply for the data type `(u)int8_t` and depending on the extension available we want to use
// a different intrinsics for `(u)int64_t`

#if defined(__AVX2__)

// multiply for avx2 for int8
static inline __m256i mul_int8(__m256i a, __m256i b) {
    // Split into two 16-bit multiplications
    __m256i aodd = _mm256_srli_epi16(a, 8);          // odd numbered elements of a
    __m256i bodd = _mm256_srli_epi16(b, 8);          // odd numbered elements of b
    __m256i muleven = _mm256_mullo_epi16(a, b);      // product of even numbered elements
    __m256i mulodd = _mm256_mullo_epi16(aodd, bodd); // product of odd  numbered elements
    mulodd = _mm256_slli_epi16(mulodd, 8);           // put odd numbered elements back in place
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    return _mm256_mask_mov_epi8(mulodd, 0x55555555, muleven);
#else
    __m256i mask = _mm256_set1_epi32(0x00FF00FF); // mask for even positions
    return _mm256_blendv_epi8(mulodd, muleven, mask);
#endif
}

// multiply for avx2 for int64
static inline __m256i mul_int64(__m256i a, __m256i b) {
    // AVX512 (with right extension) has a naive intrinsic for this multiplication, use it
#if defined(__AVX512DQ__) && defined(__AVX512VL__)
    return _mm256_mullo_epi64(a, b);
#else
    // Split into 32-bit multiplies
    __m256i bswap = _mm256_shuffle_epi32(b, 0xB1);         // swap H<->L
    __m256i prodlh = _mm256_mullo_epi32(a, bswap);         // 32 bit L*H products
    __m256i zero = _mm256_setzero_si256();                 // 0
    __m256i prodlh2 = _mm256_hadd_epi32(prodlh, zero);     // a0Lb0H+a0Hb0L,a1Lb1H+a1Hb1L,0,0
    __m256i prodlh3 = _mm256_shuffle_epi32(prodlh2, 0x73); // 0, a0Lb0H+a0Hb0L, 0, a1Lb1H+a1Hb1L
    __m256i prodll = _mm256_mul_epu32(a, b);               // a0Lb0L,a1Lb1L, 64 bit unsigned products
    return _mm256_add_epi64(prodll, prodlh3);              // a0Lb0L+(a0Lb0H+a0Hb0L)<<32, a1Lb1L+(a1Lb1H+a1Hb1L)<<32
#endif
}

#endif

#if defined(__AVX512F__)
// multiply for avx512 for int8
static inline __m512i mul_int8(__m512i a, __m512i b) {
    // Split into two 16-bit multiplications
    __m512i aodd = _mm512_srli_epi16(a, 8);                           // odd numbered elements of a
    __m512i bodd = _mm512_srli_epi16(b, 8);                           // odd numbered elements of b
    __m512i muleven = _mm512_mullo_epi16(a, b);                       // product of even numbered elements
    __m512i mulodd = _mm512_mullo_epi16(aodd, bodd);                  // product of odd  numbered elements
    mulodd = _mm512_slli_epi16(mulodd, 8);                            // put odd numbered elements back in place
    return _mm512_mask_mov_epi8(muleven, 0xAAAAAAAAAAAAAAAA, mulodd); // interleave even and odd
}

// multiply for avx512 for int64, if `__AVX512DQ__` is not available
static inline __m512i mul_int64(__m512i a, __m512i b) {
#if defined(__AVX512DQ__)
    return _mm512_mullo_epi64(a, b);
#else
    return _mm512_mullox_epi64(a, b);
#endif
}
#endif

#endif // SRC_RUNTIME_LOCAL_KERNELS_SIMD_MULTIPLY_H
