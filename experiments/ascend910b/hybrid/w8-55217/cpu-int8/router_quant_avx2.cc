// Quantize finite normal BF16 rows with the calibrated ModelSlim router tie rule.
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

static inline __m256 load_bf16(const uint16_t* src) {
    __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

extern "C" int strata_quantize_rows(const uint16_t* src, int8_t* dst, float* scales,
                                    size_t rows, size_t width) {
    if (!src || !dst || !scales || !width || width % 16) return -1;
    const __m256i magnitude = _mm256_set1_epi16(0x7fff);
    for (size_t row = 0; row < rows; ++row) {
        const uint16_t* x = src + row*width;
        __m256i peaks = _mm256_setzero_si256();
        for (size_t j = 0; j < width; j += 16) {
            __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+j));
            peaks = _mm256_max_epu16(peaks, _mm256_and_si256(bits,magnitude));
        }
        alignas(32) uint16_t max_lane[16]; _mm256_store_si256(reinterpret_cast<__m256i*>(max_lane),peaks);
        uint16_t peak = 0;
        for (uint16_t v : max_lane) if (v > peak) peak = v;
        if (!peak) { scales[row] = 0; std::memset(dst+row*width,0,width); continue; }
        const int exponent = peak >> 7, mantissa = peak & 127;
        // A subnormal scale or nonfinite input must go through the original tensor path.
        if (exponent <= 7 || exponent == 255) return 1;
        const uint32_t bits = uint32_t(peak) << 16; float absmax; std::memcpy(&absmax,&bits,sizeof(absmax));
        float scale = absmax / 127.f; scales[row] = scale;
        const __m256 divisor = _mm256_set1_ps(scale);
        int corrected = 0;
        if (exponent >= 10 && exponent <= 244) {
            if (mantissa==20 || mantissa==21 || mantissa==50) corrected=64;
            if (mantissa==82 || mantissa==83 || mantissa==111 || mantissa==112) corrected=63;
        }
        const __m256 half = _mm256_set1_ps(absmax*0.5f), sign = _mm256_set1_ps(-0.0f);
        for (size_t j=0; j<width; j+=8) {
            const __m256 v=load_bf16(x+j);
            __m256 q=_mm256_round_ps(_mm256_div_ps(v,divisor),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
            if (corrected) {
                __m256 half_mask=_mm256_cmp_ps(_mm256_andnot_ps(sign,v),half,_CMP_EQ_OQ);
                __m256 value=_mm256_or_ps(_mm256_and_ps(sign,v),_mm256_set1_ps(static_cast<float>(corrected)));
                q=_mm256_blendv_ps(q,value,half_mask);
            }
            const __m256i ints=_mm256_cvttps_epi32(q);
            __m128i words=_mm_packs_epi32(_mm256_castsi256_si128(ints),_mm256_extracti128_si256(ints,1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst+row*width+j),_mm_packs_epi16(words,words));
        }
    }
    return 0;
}
