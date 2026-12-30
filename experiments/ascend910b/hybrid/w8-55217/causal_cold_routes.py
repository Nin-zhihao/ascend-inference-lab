"""Causal cold-route fixtures for same-placement paging vs CPU/NPU measurements."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
import zipfile,pickletools

def ids_from_trace(f):
    # torch.save dictionaries contain ids first, frozen as contiguous int32 tensors.
    # Consume only explicitly supported schemas and cross-check token count against weights.
    with zipfile.ZipFile(f) as z:
        raw=lambda suffix:z.read(next(n for n in z.namelist() if n.endswith('/'+suffix)))
        data=raw('data.pkl'); ops=[a for op,a,_ in pickletools.genops(data) if op.name in ('BINUNICODE','GLOBAL')];i=ops.index('ids');dtype=next(v for v in ops[i:] if v.endswith('Storage')); assert dtype in ('torch IntStorage','torch LongStorage'),dtype
        assert raw('byteorder')==b'little';ids=np.frombuffer(raw('data/0'),dtype='<i4' if dtype=='torch IntStorage' else '<i8');assert len(ids)%8==0 and np.all((0<=ids)&(ids<256));return ids.reshape(-1,8)

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args(); obs=[json.loads(i) for i in (a.run/'batch-observed.jsonl').read_text().splitlines()]; training=collections.defaultdict(collections.Counter); steps=collections.Counter();records=[]
    for ob in obs:
        c=int(ob['requested']); step=steps[c];steps[c]+=1
        for layer in range(40):
            f=a.run/f'route-c{c}-{layer:02}-{step:03}.pt';ids=ids_from_trace(f)
            if c in (1,4):training[layer].update(ids.flatten().tolist());continue
            if ob['mode']!='DECODE':continue
            assert len(ids)==ob['rows']; ranks=sorted(range(256),key=lambda e:(-training[layer][e],e)); assert training[layer]
            for k in (64,96,128,160,192):
                mask=~np.isin(ids,ranks[:k]);cold=ids[mask]; unique=len(np.unique(cold));records.append(dict(c=c,step=step,layer=layer,slots=k,rows=len(ids),cold_routes=int(mask.sum()),unique_cold=unique,lower_bound_bytes=unique*3164160))
    print(json.dumps({f'c{c}-k{k}':{'layer_steps':len(v),'miss_bytes_mean_MiB':sum(i['lower_bound_bytes'] for i in v)/len(v)/2**20,'all_hit':sum(i['unique_cold']==0 for i in v)} for c in (8,16) for k in (128,160) if (v:=[i for i in records if i['c']==c and i['slots']==k])},indent=2)); a.out.write_text(json.dumps(dict(scope='diagnostic: C1/C4 training, later C8/C16 steps, arithmetic prompts overlap; NOT disjoint formal holdout',records=records,rankings={k:sorted(range(256),key=lambda e:(-v[e],e)) for k,v in training.items()})))
if __name__=='__main__':main()
