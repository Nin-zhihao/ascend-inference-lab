"""Tune only matrix gather tiling on a real 910B host bank, then freeze and score held-out fixtures."""
import hashlib,json,random,statistics,time
from pathlib import Path
import numpy as np
import torch,torch_npu
from handoff_device_probe import layer,paging
from sglang.kernels.ops.moe.compact_page_in import compact_page_in,_rows

# (int32 values per tile, persistent programs); metadata keeps the reference launch.
BASE=(4096,32)
CONFIGS=(BASE,(2048,32),(8192,32),(4096,16),(4096,64),(8192,64))
ROOT=Path('/probe');OUT=Path('/results')


def gather(obj,config):
    if config==BASE:
        compact_page_in(obj.hosts,obj.slots,obj.widths,obj.src,obj.dst,obj.cnt,layout=obj.layout);return
    for i,(words,unit) in enumerate(obj.layout):
        assert unit==4
        tile,programs=config if i in (0,3) else BASE
        b=min(tile,words & -words);grid=min(programs,obj.src.numel()*(words//b))
        _rows[(grid,)](obj.hosts[i:i+1],obj.slots[i:i+1],obj.src,obj.dst,obj.cnt,words,b)


def main():
    torch.npu.set_device(0);torch.set_num_threads(1);torch.npu.config.allow_internal_format=True
    src=ROOT/'costs.rPn7yt/plan';manifest=(src/'schedule.json').read_bytes();rank=(src/'ranks.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest()=='fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da'
    assert hashlib.sha256(rank).hexdigest()=='a9b49ce0d99056bfcad68c0d45d71c1bc188744d6e76cb2da26c5ae16552d0e7';hot=json.loads(rank)['rankings']['0'][:128]
    obj,_full=layer(0);rng=random.Random(13149);graphs={};tune={k:0 for k in CONFIGS}
    try:
        obj.cnt.fill_(1);obj.src.zero_();obj.dst.zero_()
        for cfg in CONFIGS:
            gather(obj,cfg);torch.npu.synchronize();g=torch.npu.NPUGraph()
            with torch.npu.graph(g):gather(obj,cfg)
            graphs[cfg]=g
        for split in ('tune','heldout'):
            arms=list(CONFIGS) if split=='tune' else list(dict.fromkeys((BASE,best)))
            jobs=[j for j in json.loads(manifest)['measure'] if j['layer']==0 and j['split']==split];assert len(jobs)==6
            with (OUT/(split+'.jsonl')).open('x',buffering=1) as log:
                for j in jobs:
                    f=ROOT/'route-fixtures-base.aybRML'/j['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==j['fixture_sha'];ids=torch.load(f,weights_only=True)['ids'].int();active=set(ids.flatten().tolist());load=sorted(active-set(hot));n=len(load);assert n==j['unique_cold'] and n>0
                    victims=[k for k,e in enumerate(hot) if e not in active][:n];assert len(victims)==n;ee=torch.tensor(load,dtype=torch.int32);vv=torch.tensor(victims,dtype=torch.int32);obj.src[:n].copy_(ee);obj.dst[:n].copy_(vv);obj.cnt.fill_(n);torch.npu.synchronize();times={k:[] for k in arms}
                    for i in range(110):
                        order=list(arms);rng.shuffle(order)
                        for cfg in order:
                            verify=i in (0,109)
                            if verify:
                                # Different physical matrix payload before each backend's checked call.
                                for table,bank in zip(obj.fields,obj.host):
                                    for v,e in zip(victims,load):paging.npu_copy_storage_h2d(table,bank[(e+1)%256:((e+1)%256)+1],slot_offset=v,num_rows=1,non_blocking=True)
                            torch.npu.synchronize();begin=time.perf_counter_ns();graphs[cfg].replay();torch.npu.synchronize();us=(time.perf_counter_ns()-begin)/1000
                            if i>=10:times[cfg].append(us)
                            if verify:
                                for table,bank in zip(obj.fields,obj.host):
                                    raw=torch.empty((128,paging.npu_row_nbytes(table)),dtype=torch.uint8,pin_memory=True);paging.npu_copy_storage_d2h(raw,table);assert torch.equal(raw[victims],bank[load]),(cfg,j['file'])
                    med={k:statistics.median(v) for k,v in times.items()}
                    if split=='tune':
                        for cfg in arms:tune[cfg]+=med[cfg]/med[BASE]
                    print(json.dumps(dict(file=j['file'],fixture_sha=j['fixture_sha'],rows=j['rows'],fetched=load,victims=victims,bytes=n*3164160,arms=[dict(tile=k[0],programs=k[1],p50_us=med[k],p95_us=float(np.percentile(v,95)),raw_us=v) for k,v in times.items()])),file=log)
            if split=='tune':
                best=min(CONFIGS,key=tune.get);(OUT/'frozen.json').write_text(json.dumps(dict(config=best,tune_scores=[(k,v) for k,v in tune.items()],criterion='Minimum sum of per-fixture P50 times normalized to stock, tie prefers first configuration; applied to heldout without retuning.'),indent=2))
    finally:
        torch.npu.synchronize();obj.host.clear()
        for bank in reversed(obj.banks):bank.close()


if __name__=='__main__': main()
