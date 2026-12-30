"""One fixed-address gather launch for the audited six ModelSlim W8 fields on A2."""
import triton
import triton.language as tl

W8_WORDS=(524288,512,1024,262144,1024,2048)

@triton.jit
def _field(host,dest,e,v,tile,F:tl.constexpr,W:tl.constexpr,B:tl.constexpr):
    hp=tl.load(host+F).to(tl.pointer_type(tl.int32))
    dp=tl.load(dest+F).to(tl.pointer_type(tl.int32))
    lane=tile*B+tl.arange(0,B)
    tl.store(dp+v*W+lane,tl.load(hp+e*W+lane))

@triton.jit
def fused_w8_rows(host,dest,src,dst,count):
    n=tl.load(count)
    for task in range(tl.program_id(0),n*196,tl.num_programs(0)):
        row=task//196;tile=task%196
        e=tl.load(src+row).to(tl.int64);v=tl.load(dst+row).to(tl.int64)
        if tile<128:
            _field(host,dest,e,v,tile,0,524288,4096)
        elif tile==128:
            _field(host,dest,e,v,0,1,512,512)
        elif tile==129:
            _field(host,dest,e,v,0,2,1024,1024)
        elif tile<194:
            _field(host,dest,e,v,tile-130,3,262144,4096)
        elif tile==194:
            _field(host,dest,e,v,0,4,1024,1024)
        else:
            _field(host,dest,e,v,0,5,2048,2048)


def fused_page_in(host,dest,width,src,dst,count,layout):
    if tuple(layout)!=tuple((w,4) for w in W8_WORDS) or host.numel()!=6 or dest.numel()!=6 or dst.numel()!=src.numel() or count.numel()!=1:
        raise ValueError('unsupported W8 physical descriptors')
    fused_w8_rows[(32,)](host,dest,src,dst,count)
