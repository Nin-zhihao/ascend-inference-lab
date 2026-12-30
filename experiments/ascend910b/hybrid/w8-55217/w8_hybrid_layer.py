"""TP1 eager hybrid. Share one slot table and the validated W8 prefill fallback."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib,json,math,os
from pathlib import Path
import torch
from .w8_paged_layer import W8PagedLayer,native,staging
from .strata_cpu.cpu_executor import CpuInt8Executor
from .hybrid_policy_w8 import FrozenSelector,Signal

@dataclass(frozen=True)
class RoutePlan:
    cold:tuple
    cold_count:int
    resident:dict
    ids:torch.Tensor
    @classmethod
    def from_slots(cls, ids, ctl):
        logical=ids.detach().cpu().int();counts=Counter(logical.flatten().tolist())
        if any(e<0 or e>=256 for e in counts):raise ValueError('H service requires valid nonpadding IDs')
        lookup={e:(slot,ctl.generations[slot]) for slot,e in enumerate(ctl.owners) if e in counts};ctl.validate(lookup)
        cold=tuple(sorted(counts.keys()-lookup.keys()));return cls(cold,sum(counts[e] for e in cold),lookup,logical)

_SHARED=None
class W8HybridLayer(W8PagedLayer):
    track_overflow_slots=True
    def __init__(self,layer,k):
        global _SHARED
        super().__init__(layer,k); from sglang.srt.runtime_context import get_server_args
        self.policy=os.environ.get('STRATA_H_POLICY','P');self.return_mode=os.environ.get('STRATA_H_RETURN','H1')
        if self.policy not in ('P','H','auto') or self.return_mode not in ('H0','H1','H2','H3'):raise ValueError('Unknown H mode')
        if _SHARED is None:
            executor=CpuInt8Executor(get_server_args().model_path);selector=None;calibration={}
            if self.policy=='auto':
                raw=Path('/strata-cost.json').read_bytes();sha=hashlib.sha256(raw).hexdigest()
                if sha!=os.environ.get('STRATA_H_COST_SHA256'):raise ValueError('Cost-table identity mismatch')
                cfg=json.loads(raw);calibration=cfg['calibration']; table=cfg['table']
                if cfg['split']!='tune' or cfg['slots']!=k or cfg['backend']!='acl_sync_mmap' or cfg['return_mode']!=self.return_mode or cfg['workers']!=executor.workers or not table:raise ValueError('Cost-table contract mismatch')
                if any(not all(math.isfinite(r[z]) and r[z]>=0 for z in ('P','H','switch_us','uncertainty_us')) or r['fixtures']<3 for r in table.values()):raise ValueError('Invalid cost evidence')
                selector=FrozenSelector(table)
            _SHARED=(executor,ThreadPoolExecutor(1),selector,calibration)
        self.cpu,self.dispatch,self.selector,self.calibration=_SHARED;self.previous='P';self.steps=0
        self.initialized_hot=False
        # All arms start with the same explicitly frozen placement, including short first requests.
        policy_path=Path('/strata-policy.json');raw=policy_path.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        if sha!=os.environ.get('STRATA_H_PLACEMENT_SHA256'):raise ValueError('initial placement SHA mismatch')
        rank=json.loads(raw)['rankings'][str(self.layer)]
        if sorted(rank)!=list(range(self.e)):raise ValueError('not a complete expert permutation')
        from sglang.kernels.ops.moe import paged_experts_npu as paging
        def load_field(j,e,v):
            row=self.host[j][e];buf=staging()[:row.numel()];buf.copy_(row);paging.npu_copy_storage_h2d(self.fields[j],buf.view(1,-1),num_rows=1,slot_offset=v)
        lease=self.ctl.acquire(rank[:k],load_field,torch.npu.synchronize);self.ctl.validate(lease);self.initialized_hot=True
        print(f'STRATA_H_INIT layer={self.layer} hot={k} placement_sha={sha} return_mode={self.return_mode} policy={self.policy}',flush=True)
    def __call__(self,x,topk):
        ids=topk.topk_ids.int();weights=topk.topk_weights
        # All paths operate on the same weights. Prefill/large steps retain global
        # route ordering and a single native finalizer. Page-in errors are fatal.
        if self.policy=='P' or x.shape[0]>16 or not x.numel():
            self.previous='P';return super().__call__(x,topk)
        plan=RoutePlan.from_slots(ids,self.ctl)
        if not plan.cold:choice,why='hot','all-resident'
        elif self.policy=='auto':choice,why=self.selector.choose(Signal(len(x),plan.cold_count,len(plan.cold),self.k,self.cpu.workers,self.calibration['bandwidth_bucket'],self.calibration['overlap_bucket']),self.previous)
        else:choice,why='H','fixed'
        if choice=='P':self.previous=choice;return super().__call__(x,topk)
        # Hybrid runs do not evict anyone. Refresh hot timestamps so that a later
        # paging step does not incorrectly treat actively used slots as cold.
        lease=self.ctl.acquire(list(plan.resident),lambda *_: (_ for _ in ()).throw(RuntimeError('unplanned H page-in')),torch.npu.synchronize);self.ctl.validate(lease)
        slot=torch.tensor([plan.resident[e][0] if e in plan.resident else -1 for e in range(256)],device=x.device,dtype=torch.int32)[ids.long()]
        if choice=='hot':return native(x,slot,weights,self.fields)
        self.previous='H'; mode=self.return_mode; cpu_x=x.detach().cpu();cpu_w=weights.float().cpu() if mode=='H3' else None
        def cold_job():
            routes=self.cpu.run(self.layer,cpu_x,plan.ids,plan.cold)
            if mode=='H2':
                selected=torch.zeros_like(plan.ids,dtype=torch.bool)
                for e in plan.cold:selected|=plan.ids==e
                pos=torch.where(selected.flatten())[0]; return pos.int(),routes.flatten(0,1)[pos]
            if mode=='H3':return (routes*cpu_w[:,:,None]).sum(1)
            return routes
        if mode!='H0':future=self.dispatch.submit(cold_job)
        hot=native(x,slot.clamp_min(0),weights.masked_fill(slot<0,0),self.fields)
        if mode=='H0':torch.npu.synchronize();cold=cold_job()
        else:cold=future.result()
        if mode=='H2':
            pos,buf=cold;pos=pos.to(x.device).long();partial=torch.zeros_like(x,dtype=torch.float32);partial.index_add_(0,pos//ids.shape[1],buf.to(x.device)*weights.flatten()[pos,None].float());up=pos.numel()*4+buf.numel()*4
        elif mode=='H3':partial=cold.to(x.device);up=cold.numel()*4
        else:partial=(cold.to(x.device)*weights.float()[:,:,None]).sum(1);up=cold.numel()*4
        self.steps+=1
        if self.layer==0 and (self.steps<=10 or self.steps%64==0):print(f'STRATA_H_FORWARD mode={mode} reason={why} rows={len(x)} cold_routes={plan.cold_count} experts={len(plan.cold)} return_bytes={up}',flush=True)
        return (hot.float()+partial).to(x.dtype)
