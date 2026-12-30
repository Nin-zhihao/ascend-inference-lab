"""Select traces without using measured timing; training partition exclusively sets residency."""
import argparse,collections,hashlib,json
from pathlib import Path
from causal_cold_routes import ids_from_trace

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();steps=[json.loads(i) for i in (a.run/'actual-steps.jsonl').read_text().splitlines()];freq=collections.defaultdict(collections.Counter);input_seal=(a.run/'source.sha256').read_text();assert '82eeef60ef2bc00b01ad50710fa9e9f964c11ff7e82713ce9c01441b02892167' in input_seal
    def path(s,l):return a.run/f"{s['batch']}.l{l:02}.s{s['step']:03}.pt"
    # Fit popularity on prefill of tune only. Decode tune is reserved for measuring costs.
    for s in steps:
        if s['batch'].startswith('tune-') and s['mode']=='EXTEND':
            for l in range(40):freq[l].update(ids_from_trace(path(s,l)).flatten().tolist())
    assert len(freq)==40;hot={l:sorted(range(256),key=lambda e:(-v[e],e)) for l,v in freq.items()};a.out.mkdir(exist_ok=False);(a.out/'ranks.json').write_text(json.dumps(dict(rankings=hot,source='tune prefill only',input_seal=input_seal)));selected=[];nothit=[]
    for split in ('tune','heldout'):
        for c in (8,16):
            for l in (0,10,20,30,39):
                choices=[]
                for s in steps:
                    if (s['batch'],s['mode'],s['rows'])!=(f'{split}-c{c}','DECODE',c):continue
                    f=path(s,l);ids=ids_from_trace(f);assert ids.shape==(c,8);cold=[int(e) for e in ids.flatten() if e not in hot[l][:128]];item=dict(split=split,rows=c,layer=l,step=s['step'],file=f.name,fixture_sha=hashlib.sha256(f.read_bytes()).hexdigest(),unique_cold=len(set(cold)),cold_routes=len(cold));(choices if cold else nothit).append(item)
                # Fixed temporal selection, independent of candidates and their runtimes.
                selected.extend(choices[:3])
    assert all(any(r['split']==s and r['rows']==c for r in selected) for s in ('tune','heldout') for c in (8,16));(a.out/'schedule.json').write_text(json.dumps(dict(measure=selected,all_hit=nothit),indent=2))
if __name__=='__main__':main()
