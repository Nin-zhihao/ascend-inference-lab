// Exact signed dot products for ModelSlim W8. Inputs must fit an int32 sum.
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

static int32_t scalar(const int8_t* x, const int8_t* w, size_t n) {
    int32_t total = 0;
    for (size_t i = 0; i < n; ++i) total += int32_t{x[i]} * w[i];
    return total;
}

__attribute__((target("avx2")))
static int32_t sum_lanes(__m256i v) {
    int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), v);
    int32_t total = 0;
    for (int32_t lane : lanes) total += lane;
    return total;
}

__attribute__((target("avx2")))
static int32_t avx2(const int8_t* x, const int8_t* w, size_t n) {
    __m256i total = _mm256_setzero_si256();
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        auto a = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x+i)));
        auto b = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+i)));
        total = _mm256_add_epi32(total, _mm256_madd_epi16(a, b));
    }
    return sum_lanes(total) + scalar(x+i, w+i, n-i);
}

__attribute__((target("avx2,avxvnni")))
static int32_t vnni(const int8_t* x, const int8_t* w, size_t n, int32_t weight_sum) {
    __m256i total = _mm256_setzero_si256();
    const auto sign = _mm256_set1_epi8(-128);
    size_t i = 0;
    for (; n-i >= 32; i += 32) {
        auto a = _mm256_xor_si256(sign, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+i)));
        auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+i));
        total = _mm256_dpbusd_avx_epi32(total, a, b);
    }
    // The biased unsigned product includes +128*w only for vector lanes.
    for (size_t tail = i; tail < n; ++tail) weight_sum -= w[tail];
    return sum_lanes(total) - 128 * weight_sum + scalar(x+i, w+i, n-i);
}

extern "C" int w8_isa_mask() {
    return 1 | (__builtin_cpu_supports("avx2") ? 2 : 0) |
           (__builtin_cpu_supports("avxvnni") ? 4 : 0);
}

extern "C" int w8_matvec(const int8_t* x, const int8_t* w, const int32_t* sums,
                       int32_t* output, size_t width, size_t rows, int mode) {
    if (width == 0 || width > 32768 || mode < 0 || mode > 2 ||
        !(w8_isa_mask() & (1 << mode)) || (mode == 2 && sums == nullptr)) return -1;
    for (size_t row = 0; row < rows; ++row) {
        const auto* weights = w + row * width;
        if (mode == 2) output[row] = vnni(x, weights, width, sums[row]);
        else if (mode == 1) output[row] = avx2(x, weights, width);
        else output[row] = scalar(x, weights, width);
    }
    return 0;
}
// Prepacked 32-byte blocks. Reuse each weight block across up to four input rows.
__attribute__((target("avx2,avxvnni")))
static void grouped4(const int8_t* x,const int8_t* w,const int32_t* sums,int32_t* out,
                     size_t width,size_t rows,size_t tokens) {
    const auto sign=_mm256_set1_epi8(-128);
    for(size_t t=0;t<tokens;t+=4){
        size_t active=tokens-t<4?tokens-t:4;
        for(size_t row=0;row<rows;row++){
            __m256i acc[4]={};
            for(size_t k=0;k<width;k+=32){
                auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+row*width+k));
                for(size_t j=0;j<active;j++){
                    auto a=_mm256_xor_si256(sign,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+(t+j)*width+k)));
                    acc[j]=_mm256_dpbusd_avx_epi32(acc[j],a,b);
                }
            }
            for(size_t j=0;j<active;j++) out[(t+j)*rows+row]=sum_lanes(acc[j])-128*sums[row];
        }
    }
}
extern "C" int w8_grouped(const int8_t* x,const int8_t* w,const int32_t* sums,int32_t* out,
                          size_t width,size_t rows,size_t tokens){
    if(!x||!w||!sums||!out||!width||width%32||width>32768||!(w8_isa_mask()&4))return -1;
    grouped4(x,w,sums,out,width,rows,tokens);return 0;
}
