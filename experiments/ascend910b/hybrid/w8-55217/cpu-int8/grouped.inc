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
