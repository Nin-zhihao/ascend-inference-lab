"""CPU experiment: quantize each token with a cold route once; skip hot-only token rows."""
import torch

def run_sparse(executor,layer,x,ids,cold):
    if ids.ndim!=2 or len(x)!=len(ids) or x.device.type!='cpu' or ids.device.type!='cpu':raise ValueError('CPU route contract')
    routes=torch.zeros((*ids.shape,x.shape[-1]),dtype=torch.float32)
    if not cold:return routes
    if len(cold)!=len(set(cold)) or any(not 0<=e<256 for e in cold):raise ValueError('invalid cold experts')
    # Row-major nonzero gives the original route slot, including duplicated IDs.
    lut=torch.zeros(256,dtype=torch.bool);lut[list(cold)]=True
    if ids.numel() and not (ids.min()>=0 and ids.max()<256):raise ValueError('invalid routed expert')
    token,rank=torch.where(lut[ids.long()]);
    if token.numel()==0:return routes
    active,inverse=torch.unique_consecutive(token,return_inverse=True);index=ids[token,rank]
    from strata_cpu.cpu_executor import quant
    q,sc=quant(x.index_select(0,active));jobs=[]
    def work(positions,pack):
        rows=inverse[positions];g,u=executor.project(q[rows],sc[rows],pack[0]).float().chunk(2,-1);aq,asc=quant(torch.nn.functional.silu(g)*u);return positions,executor.project(aq,asc,pack[1])
    for start in range(0,len(cold),executor.workers):
        jobs=[]
        for e in cold[start:start+executor.workers]:
            at=torch.where(index==e)[0];
            if at.numel():jobs.append(executor.pool.submit(work,at,executor.get(layer,e)))
        for f in jobs:
            at,v=f.result();routes[token[at],rank[at]]=v.float()
    return routes
