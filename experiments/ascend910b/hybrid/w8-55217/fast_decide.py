"""Complete-hit shortcut; misses use the exact pinned LRU fallback."""
import triton
import triton.language as tl
from paged_experts_npu_policy import _apply_lru

@triton.jit
def fast_decide(Topk,Weights,Step,SlotExpert,ExpertSlot,SlotLastuse,Src,Dst,Count,RunIds,RunW,T:tl.constexpr,E:tl.constexpr,K:tl.constexpr,BLOCK_T:tl.constexpr,BLOCK_K:tl.constexpr):
    idx=tl.arange(0,BLOCK_T)
    ids=tl.load(Topk+idx,mask=idx<T,other=-1).to(tl.int32)
    valid=(ids>=0)&(ids<E)
    slots=tl.load(ExpertSlot+tl.where(valid,ids,0),mask=valid,other=-1)
    if tl.max(tl.where(valid & (slots<0),1,0),0)==0:
        now=tl.load(Step)+1
        # All duplicate route lanes write the same timestamp; atomic max also
        # preserves deterministic replacement age when the next step misses.
        tl.atomic_max(SlotLastuse+tl.maximum(slots,0),now+tl.zeros((BLOCK_T,),tl.int32),mask=valid,sem='relaxed')
        tl.store(Step,now);tl.store(Count,0)
    else:
        _apply_lru(Topk,Step,SlotExpert,ExpertSlot,SlotLastuse,Src,Dst,Count,T,E,K,BLOCK_K)
    mapped=tl.load(ExpertSlot+tl.where(valid,ids,0),mask=valid,other=-1);active=valid&(mapped>=0)
    w=tl.load(Weights+idx,mask=idx<T,other=0.)
    tl.store(RunIds+idx,tl.where(active,mapped,0),mask=idx<T);tl.store(RunW+idx,tl.where(active,w,0.),mask=idx<T)
