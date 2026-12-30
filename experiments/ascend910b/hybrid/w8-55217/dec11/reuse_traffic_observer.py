"""Read actual W8 page-in counts of a completed production forward, in diagnostic runs only."""
import json
from pathlib import Path
import torch

ROOT=Path('/evidence')
PAGERS=None

def after_runner(runner,batch,output,replayed):
    global PAGERS
    active=ROOT/'traffic-active'
    if not active.exists():return
    if PAGERS is None:
        mods=[getattr(m,'_strata_paged',None) for m in runner.model.modules()]
        PAGERS=sorted([v for v in mods if v is not None and getattr(v,'device_pager',False)],key=lambda p:p.layer)
        assert len(PAGERS)==36 and len({p.layer for p in PAGERS})==36
    mode=batch.forward_mode.name;rows=len(batch.input_ids);decode=batch.forward_mode.is_decode()
    if decode:
        assert replayed and rows==len(batch.seq_lens)
        counts=torch.cat([p.cnt.view(1) for p in PAGERS]).cpu().tolist();sources=['device_cnt']*len(PAGERS)
        assert all(0<=count<=min(rows*8,p.k) for p,count in zip(PAGERS,counts))
    else:
        assert not replayed and all(rows*8>p.k for p in PAGERS)
        counts=[];sources=[]
        for p in PAGERS:
            record=p._traffic_snapshot
            assert record['rows']==rows and record['calls']==p.calls
            counts.append(record['misses']);sources.append(record['path'])
            p._traffic_snapshot=None
    ids=[p.layer for p in PAGERS];units=[p.bytes for p in PAGERS];assert all(w==3164160 for w in units)
    rec=dict(mode=mode,replayed=bool(replayed),rows=rows,rids=list(batch.rids),seq_lens=batch.seq_lens.cpu().tolist(),req_slots=batch.req_pool_indices.cpu().tolist(),layers=ids,page_ins=counts,sources=sources,payload_bytes=sum(v*w for v,w in zip(counts,units)))
    with (ROOT/'traffic.jsonl').open('a') as out:print(json.dumps(rec),file=out)
