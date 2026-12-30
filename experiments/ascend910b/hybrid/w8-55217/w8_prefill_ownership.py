"""Publish the six-field writes completed by the host fallback to the captured device LRU.

The returned vectors describe physical slots, not a desired popularity placement. The
caller starts empty on each host fallback. Ages mark all occupied slots equally new.
"""
def tables(owners,expert_count):
    if not owners or len(owners)>expert_count:raise ValueError('bad slot count')
    reverse=[-1]*expert_count
    for slot,e in enumerate(owners):
        if e==-1:continue
        if not 0<=e<expert_count or reverse[e]!=-1:raise ValueError('invalid physical owner')
        reverse[e]=slot
    return list(owners),reverse,[int(e!=-1) for e in owners]

def publish(obj,owners):
    import torch
    s,e,a=tables(owners,obj.e)
    # Keep captured tensor/storage addresses. All publications and the next
    # consumer use the caller's current NPU stream; no reader on another stream.
    for dest,val in ((obj.se,s),(obj.es,e),(obj.ages,a)):dest.copy_(torch.tensor(val,dtype=dest.dtype))
    obj.step.fill_(1);obj.cnt.zero_()
