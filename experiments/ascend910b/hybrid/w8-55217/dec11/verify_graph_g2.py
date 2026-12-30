"""Compute G2 only from complete AB/BA equal-layout runs and in-request board samples."""
import argparse,json,math,statistics
from pathlib import Path
MIB=2**20

def read(f):return json.loads(f.read_text())
def assess(root):
    pools=read(root/'pool-storage.json');measure=read(root/'g2-window.json');board=[json.loads(i) for i in (root/'board-window.jsonl').read_text().splitlines()];alloc=[json.loads(i) for i in (root/'allocator-window.jsonl').read_text().splitlines()];lo,hi=measure['start'],measure['end'];samples=[i for i in board if lo<=i['begin']<=i['end']<=hi];assert len(samples)>=3 and measure['success'] and measure['model'] and measure['input_digest'];assert alloc
    peak=max(i['board_mib'] for i in samples);idle=measure['idle_board_mib'];kv=pools['physical_bytes']['kv'];gdn=pools['physical_bytes']['gdn'];net=(peak-idle)*MIB-kv-gdn;assert net>0;return pools,measure,dict(measured_peak_mib=peak,idle_mib=idle,net_bytes=net,board_samples=len(samples),max_allocator_reserved=max(i['peak_reserved'] for i in alloc),max_allocator_allocated=max(i['peak_allocated'] for i in alloc))

def inventory(root,slots):
    def lines(name):return [json.loads(v) for v in (root/name).read_text().splitlines()]
    actual=lines('expert-storage.jsonl');assert len(actual)==40 and {v['layer'] for v in actual}==set(range(40));widths={'w13_weight':2097152,'w13_weight_scale':2048,'w13_weight_offset':4096,'w2_weight':1048576,'w2_weight_scale':4096,'w2_weight_offset':8192}
    for v in actual:
        assert set(v['fields'])==set(widths)
        for name,field in v['fields'].items():count=slots[v['layer']] if isinstance(slots,list) else slots;assert field['shape'][0]==count and field['bytes']==count*widths[name] and field['fmt']==(29 if name in ('w2_weight','w13_weight') else 2)
    process=lines('process-memory.jsonl');cg=lines('cgroup.jsonl');measure=read(root/'g2-window.json');lo,hi=measure['start'],measure['end'];window=[r for r in process if lo<=r['time']<=hi];assert process and cg and all(r['memory.swap.current']==0 for r in cg)
    maxima=lambda ls,keys:{k:max(r[k] for r in ls) for k in keys} if ls else None
    keys=('Rss','Pss','Pss_Anon','Pss_File','Locked','VmLck');return dict(expert_physical_bytes=sum(f['bytes'] for row in actual for f in row['fields'].values()),slots_per_layer=slots,host_process_peak_bytes=maxima(process,keys),host_in_window_peak_bytes=maxima(window,keys),host_window_samples=len(window),host_cgroup_peaks=maxima(cg,['memory.peak','anon','file','file_mapped','unevictable','memory.swap.current']),meaning='Rss sums per-process mappings incl shared pages; Pss apportions them. OS locked/unevictable metrics are not a driver DMA pin audit.')

def paired(b,c):
    bp,bm,br=assess(b);cp,cm,cr=assess(c)
    if bp!=cp:raise ValueError('KV/GDN physical layouts differ')
    for data,root,k in [(br,b,256),(cr,c,read(Path('host-budget.2nejYv/plan.json'))['slots'])]:
        data.update(inventory(root,k));data['kv_bytes']=bp['physical_bytes']['kv'];data['gdn_bytes']=bp['physical_bytes']['gdn'];data['non_kv_other_bytes']=data['net_bytes']-data['expert_physical_bytes'];assert data['non_kv_other_bytes']>=0
    for key in ['input_digest','output_digest','workload','mode','checkpoint','hbm_limit']:assert bm[key]==cm[key],key
    assert bm['container_id']!=cm['container_id'] and bm['image_id']!=cm['image_id'];delta=br['net_bytes']-cr['net_bytes'];rel=delta/br['net_bytes'];return dict(base=br,candidate=cr,reduction_gib=delta/2**30,reduction_fraction=rel,meets_threshold=delta>=8*2**30 and rel>=.20),[bm,cm]

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs=6,type=Path,help='B0 P B0 P B0 P in logical pairing order');a=p.parse_args();rows=[];ids=set();arms=[set(),set()];prior=-math.inf
    for n in range(3):
        row,m=paired(*a.paths[2*n:2*n+2]);assert all(i['container_id'] not in ids for i in m);ids.update(i['container_id'] for i in m);[arms[j].add(i['image_id']) for j,i in enumerate(m)];ordered=m if n%2==0 else m[::-1];assert prior<ordered[0]['start']<ordered[0]['end']<ordered[1]['start']<ordered[1]['end'];prior=ordered[1]['end'];rows.append(row)
    assert all(len(s)==1 for s in arms); print(json.dumps(dict(rounds=rows,median_reduction_gib=statistics.median(r['reduction_gib'] for r in rows),all_three_meet_threshold=all(r['meets_threshold'] for r in rows)),indent=2))
if __name__=='__main__':main()
