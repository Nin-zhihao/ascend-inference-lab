// Experimental 4-token x 4-output VNNI tile for native signed ModelSlim weights.
// Same algebra and scale pipeline as w8_grouped; no repacking or quantization.
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
static __attribute__((target("avx2,avxvnni"))) void tile(const int8_t* x,const int8_t* w,const int32_t* sums,int32_t* out,size_t n,size_t m,size_t t) {
    const auto sign=_mm256_set1_epi8(-128);
    for(size_t i=0;i<t;i+=4) for(size_t j=0;j<m;j+=4) {
        size_t ti=t-i<4?t-i:4, mj=m-j<4?m-j:4;
        __m256i acc[4][4]{};
        for(size_t k=0;k<n;k+=32) {
            __m256i a[4]; for(size_t u=0;u<ti;u++) a[u]=_mm256_xor_si256(sign,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+(i+u)*n+k)));
            for(size_t v=0;v<mj;v++) { auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+(j+v)*n+k));for(size_t u=0;u<ti;u++) acc[v][u]=_mm256_dpbusd_avx_epi32(acc[v][u],a[u],b); }
        }
        for(size_t v=0;v<mj;v++) for(size_t u=0;u<ti;u++) {
            int32_t lanes[8];_mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),acc[v][u]);int32_t val=-128*sums[j+v];for(auto z:lanes) val+=z;out[(i+u)*m+j+v]=val;
        }
    }
}
extern "C" int w8_tiled(const int8_t* x,const int8_t* w,const int32_t* sums,int32_t* out,size_t n,size_t m,size_t t) {
    if(!x||!w||!sums||!out||!n||n%32||n>32768||!__builtin_cpu_supports("avxvnni"))return -1;
    tile(x,w,sums,out,n,m,t);return 0;
}
