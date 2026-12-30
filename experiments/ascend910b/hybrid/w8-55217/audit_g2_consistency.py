"""Audit G2 output instability within each engine as well as across matched pairs."""
import argparse, itertools, json, statistics
from pathlib import Path
from verify_g2 import assess,inventory
def compare(a,b):
    common=[]
    for x,y in zip(a,b,strict=True):
        assert len(x)==len(y)==64
        common.append(next((i for i in range(64) if x[i]!=y[i]),64))
    return dict(exact_requests=common.count(64),common_prefix_per_request=common)
def main():
    p=argparse.ArgumentParser();p.add_argument('series',type=Path);args=p.parse_args()
    pairs={'base':[],'candidate':[]};vals={};results={};layouts=[];inputs=set()
    for line in (args.series/'order.txt').read_text().splitlines():
        arm,name=line.split();r=Path(name);pools,meta,resources=assess(r);inv=inventory(r,256 if arm=='base' else 128);layouts.append(pools);inputs.add(meta['input_digest'])
        ids=json.loads((r/'g2-output-ids.json').read_bytes());assert len(ids)==8
        pairs[arm].append(name);vals[name]=ids;results[name]=dict(net_bytes=resources['net_bytes'],peak_board_mib=resources['measured_peak_mib'],window_seconds=meta['end']-meta['start'],digest=meta['output_digest'],expert_bytes=inv['expert_physical_bytes'])
    assert len(inputs)==1 and all(p==layouts[0] for p in layouts)
    within={s:[dict(a=a,b=b,**compare(vals[a],vals[b])) for a,b in itertools.combinations(paths,2)] for s,paths in pairs.items()}
    paired=[dict(a=a,b=b,**compare(vals[a],vals[b]),observed_net_reduction_GiB=(results[a]['net_bytes']-results[b]['net_bytes'])/2**30,observed_net_reduction_fraction=1-results[b]['net_bytes']/results[a]['net_bytes']) for a,b in zip(pairs['base'],pairs['candidate'])]
    print(json.dumps(dict(scope='Read-only resource and reproducibility diagnostic; mismatched output IDs cannot pass G2.',runs=results,within=within,paired=paired),indent=2))
if __name__=='__main__':main()
