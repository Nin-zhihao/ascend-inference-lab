from pathlib import Path
import csv
import json
import re
from statistics import median

root = Path(__file__).resolve().parents[1] / 'results'
lines = (root/'mesh950-final.log').read_text(errors='replace').splitlines()
assert 'RC 0' in lines
samples = []
for line in lines:
    if not line.startswith('PORTS '):
        continue
    h, rows = json.loads(line[6:])
    assert len(h)==4 and all(' OK ' in x for x in h)
    assert [(x[0],x[1]) for x in rows] == [(i,j) for i in range(4) for j in (4,5,6)]
    if any(x[4] for x in rows) or max(x[2] for x in rows)-min(x[2] for x in rows)>.05:
        continue
    data = [[float(re.search(k+r':\s*([0-9.]+) MB/sec',x[5])[1])/1000 for x in rows] for k in ('TX','RX')]
    samples.append((min(x[2] for x in rows),max(x[3] for x in rows),*data))

with (root/'mesh950.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['MiB_per_peer','round','samples','payload_GBs','TX_GBs','RX_GBs','min_port_GBs','max_TX_GBs']+[f'NPU{i}_TXRX_GBs' for i in range(4)])
    for mb in (1,8,32,64):
        assert all(f'PASS {mb} {r}' in lines for r in range(4))
        results=[]
        for rep in range(3):
            ranks=[l.split() for l in lines if l.startswith(f'MESH {mb} {rep} ')]
            assert sorted(int(x[3]) for x in ranks)==list(range(4)) and len({x[4] for x in ranks})==1
            starts=[float(x[5]) for x in ranks]
            ends=[float(x[6]) for x in ranks]
            payload=12*mb*2**20*int(ranks[0][4])/(max(ends)-min(starts))/1e9
            valid=[(t,r) for a,b,t,r in samples if a>=max(starts) and b<=min(ends)]
            assert valid
            row=[payload,median(sum(t) for t,r in valid),median(sum(r) for t,r in valid),min(min(t+r) for t,r in valid),max(sum(t) for t,r in valid)]
            for i in range(4):
                row.append(median(sum(t[3*i:3*i+3]+r[3*i:3*i+3]) for t,r in valid))
            results.append(row)
            w.writerow([mb,rep,len(valid),*row])
        print(mb,[round(median(col),3) for col in zip(*results)],max(x[4] for x in results))
