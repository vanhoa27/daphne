#pragma once

#include <immintrin.h>

// multiply for avx2 for int8 (non saturating)
inline __m256i mul_int8(__m256i a, __m256i b) {
    // avx2 can only multiply 16/32 bit integers

    // sign extend to 16 bit
    const __m256i a_low = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a));
    const __m256i a_high = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1));

    const __m256i b_low = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
    const __m256i b_high = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));

    // multiply
    const __m256i ab_low = _mm256_mullo_epi16(a_low, b_low);
    const __m256i ab_high = _mm256_mullo_epi16(a_high, b_high);

    // wrap around
    const __m256i mask = _mm256_set1_epi16(0x00FF);

    // discard 16 high bits
    __m256i ab_low_masked = _mm256_and_si256(ab_low, mask);
    __m256i ab_high_masked = _mm256_and_si256(ab_high, mask);

    // pack the lower 16 bits to int8 (a,b,a,b, ...)
    __m256i packed = _mm256_packus_epi16(ab_low_masked, ab_high_masked);

    // we need to shuffle to get (a,a,...,b,b,...)
    return _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
}

// multiply for avx2 for int64
inline __m256i mul_int64(__m256i a, __m256i b) {
    // avx2 can only multiply 16/32 bit integers

    // mask to extract lower 32 bits
    const __m256i mask_low = _mm256_set1_epi64x(0xFFFFFFFFLL);

    // extract lower 32 bits
    const __m256i a_low = _mm256_and_si256(a, mask_low);
    const __m256i b_low = _mm256_and_si256(b, mask_low);

    // extract upper 32 bits
    const __m256i a_high = _mm256_srli_epi64(a, 32);
    const __m256i b_high = _mm256_srli_epi64(b, 32);

    // multiply all parts (a_high x b_high is discarded as it would overflow most likely)
    const __m256i ab_low = _mm256_mullo_epi32(a_low, b_low);
    const __m256i a_low_b_high = _mm256_mullo_epi32(a_low, b_high);
    const __m256i a_high_b_low = _mm256_mullo_epi32(a_high, b_low);

    // shift
    const __m256i a_low_b_high_shift = _mm256_slli_epi64(a_low_b_high, 32);
    const __m256i a_high_b_low_shift = _mm256_slli_epi64(a_high_b_low, 32);

    // add (mod 2^64, natural wrap‑around)
    const __m256i sum01 = _mm256_add_epi64(ab_low, a_low_b_high_shift);
    return _mm256_add_epi64(sum01, a_high_b_low_shift);
}
