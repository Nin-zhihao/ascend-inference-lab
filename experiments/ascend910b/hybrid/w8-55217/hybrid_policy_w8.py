"""Frozen CPU/page decision table. No prediction from held-out labels or forced D2H sync."""
from dataclasses import dataclass
import json, math, statistics

@dataclass(frozen=True)
class Signal:
    rows:int
    cold_routes:int
    unique_cold:int
    slots:int
    free_workers:int
    bandwidth_bucket:str
    overlap_bucket:str
    def __post_init__(self):
        if self.rows<1 or self.slots<1 or not 0<=self.unique_cold<=self.cold_routes<=8*self.rows or self.free_workers<0:raise ValueError('invalid route signal')
    def key(self):
        # Bucket bounds freeze before tuning. No interpolation across devices, modes or phases.
        bucket=lambda x:0 if x==0 else 1<<(x-1).bit_length()
        return ':'.join(map(str,(bucket(self.rows),bucket(self.cold_routes),bucket(self.unique_cold),self.slots,self.free_workers,self.bandwidth_bucket,self.overlap_bucket)))

class FrozenSelector:
    def __init__(self,table,default='P'):
        if default not in ('P','H'):raise ValueError(default)
        self.table=table;self.default=default
    def choose(self,sig,previous=None):
        if not sig.cold_routes:return 'hot','all-resident'
        if sig.free_workers==0:return 'P','no-cpu-worker'
        row=self.table.get(sig.key());keep=previous or self.default
        if keep not in ('P','H'):keep=self.default
        if row is None:return self.default,'unmeasured'
        alt='H' if keep=='P' else 'P';saving=row[keep]-row[alt]
        if saving>row['switch_us']+row['uncertainty_us']:return alt,'measured-saving'
        return keep,'hysteresis'

def freeze(samples,required_samples=100):
    bins={}; seen=set()
    for r in samples:
        if r['split']!='tune':raise ValueError('do not fit with held-out data')
        if not r['verified_output'] or r['actual_backend'] not in ('P','H'):raise ValueError('unverified backend or output')
        s=Signal(**r['signal']);identity=(r['fixture_sha'],r['layer'],r['step']);w=r['actual_backend'];key=(identity,w)
        if key in seen:raise ValueError('duplicate evidence')
        seen.add(key);v=r['samples_us']; switch=r['measured_switch_us'];
        if len(v)<required_samples or any(not math.isfinite(x) or x<=0 for x in v) or not math.isfinite(switch) or switch<0:raise ValueError('missing timings')
        pair=bins.setdefault(s.key(),{}).setdefault(identity,{});pair[w]=(statistics.median(v),switch)
    out={}
    for k,rows in bins.items():
        if any(set(pair)!={'P','H'} for pair in rows.values()):raise ValueError('P/H routes not paired')
        differences=[r['P'][0]-r['H'][0] for r in rows.values()];med=statistics.median(differences)
        # Between-fixture spread; single-fixture wins cannot trigger automatic selection.
        if len(rows)<3:continue
        out[k]={a:statistics.median(p[a][0] for p in rows.values()) for a in ('P','H')};out[k].update(fixtures=len(rows),switch_us=max(el[1] for p in rows.values() for el in p.values()),uncertainty_us=statistics.median(abs(x-med) for x in differences))
    return out
