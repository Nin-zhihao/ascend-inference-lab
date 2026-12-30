"""Separate actual graph decode page-ins and uncaptured prefill copies for ordered W8 requests."""
import hashlib,json,sys
from pathlib import Path

def arm(run):
    read=lambda p:json.loads(p.read_bytes());cfg=read(run/'container.json')[0];env=dict(v.split('=',1) for v in cfg['Config']['Env']);assert cfg['Image']=='sha256:3b55ad41910c2e3e8af3aadf297d98310f5d63f8144b3eb692d9d541e27c72a5' and env['STRATA_W8_GATHER_WAVE']==env['STRATA_W8_DEVICE_PAGER']=='1';assert cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and not cfg['State']['OOMKilled'];events=list(map(json.loads,(run/'traffic.jsonl').read_bytes().splitlines()));shape=[];totals={};per_layer={}
    for e in events:
        assert len(e['layers'])==len(e['sources'])==len(e['page_ins'])==36 and len(set(e['layers']))==36 and sum(e['page_ins'])*3164160==e['payload_bytes']
        assert (e['mode']=='DECODE')==e['replayed'] and all(type(n) is int and n>=0 for n in e['page_ins']);shape.append([e['mode'],e['rows'],e['rids'],e['seq_lens'],e['req_slots']]);totals[e['mode']]=totals.get(e['mode'],0)+e['payload_bytes']
        for l,src,n in zip(e['layers'],e['sources'],e['page_ins']):
            assert (src=='device_cnt')==e['replayed'];key=f'{l}:{src}';per_layer[key]=per_layer.get(key,0)+n
    assert {'DECODE','EXTEND'}==set(totals);assert sum(e['rows'] for e in events if e['mode']=='EXTEND')==8192
    return dict(reuse=env['STRATA_W8_REUSE_PREFILL'],shape=shape,payload_bytes=totals,per_layer_rows=per_layer,output=read(run/'traffic-output.json'),image=cfg['Image'],container=cfg['Id'])

if __name__=='__main__':
    root=Path(sys.argv[1]);paths=[Path(s.split()[1]) for s in (root/'order').read_text().splitlines()];a,b=map(arm,paths);assert [a['reuse'],b['reuse']]==['0','1'] and a['container']!=b['container'] and a['output'].keys()==b['output'].keys();shape=a['shape']==b['shape'];same=sum(a['output'][rid]==b['output'][rid] for rid in a['output']); ratios={k:b['payload_bytes'][k]/n for k,n in a['payload_bytes'].items() if n} if shape and same==8 else None
    for r in (a,b):r.pop('output')
    print(json.dumps(dict(arms=[a,b],same_schedule=shape,identical_sequences=same,comparable_payload_ratios=ratios,scope='Real 8x1024 -> 64 ordered diagnostic, logical six-field payload at actual submission and device miss counters after replay. Per-call observations add synchronization. No performance or G2 claims.'),indent=2))
