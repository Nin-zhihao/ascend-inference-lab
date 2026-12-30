"""Bound graph launch size independently of slot capacity; dynamic trip count from device."""
import triton
import triton.language as tl

@triton.jit
def _rows(host_ptr, destination_ptr, src, dst, count, WORDS:tl.constexpr, BLOCK:tl.constexpr):
    n=tl.load(count)
    tiles:tl.constexpr=WORDS//BLOCK
    for task in range(tl.program_id(0),n*tiles,tl.num_programs(0)):
        row=task//tiles; tile=task%tiles
        expert=tl.load(src+row).to(tl.int64); slot=tl.load(dst+row).to(tl.int64)
        hs=tl.load(host_ptr).to(tl.pointer_type(tl.int32)); ds=tl.load(destination_ptr).to(tl.pointer_type(tl.int32))
        offset=tile*BLOCK+tl.arange(0,BLOCK)
        tl.store(ds+slot*WORDS+offset,tl.load(hs+expert*WORDS+offset))


def compact_page_in(host,dest,width,src,dst,count,layout):
    for i,(words,word_bytes) in enumerate(layout):
        if word_bytes!=4 or words<1: raise ValueError('only aligned int32 rows are supported')
        block=min(4096,words&-words)
        _rows[(min(32,src.numel()*(words//block)),)](host[i:i+1],dest[i:i+1],src,dst,count,words,block)
