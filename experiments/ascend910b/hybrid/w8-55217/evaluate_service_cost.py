"""Freeze a selector on paired service-path traces, score unseen fixtures separately."""
import argparse,hashlib,json,math,statistics
from pathlib import Path
from hybrid_policy_w8 import Signal,FrozenSelector,freeze


def evaluate(plan, root, output):
    sched=json.loads((plan/'schedule.json').read_text())['measure']; placement=hashlib.sha256((plan/'ranks.json').read_bytes()).hexdigest();samples=[];held=[];source=set();images=set();seen=set()
    cal={'bandwidth_bucket':'sync-mmap-isolated','overlap_bucket':'eager-h1-4p'} # static experimental regime; not a runtime bandwidth estimate
    for j in sched:
        m=json.loads((root/(Path(j['file']).stem+'.json')).read_text());assert all(m[k]==v for k,v in j.items()); ident=j['fixture_sha'];assert ident not in seen;seen.add(ident);source.add(m['source_sha']);images.add(m['image_sha']);assert m['placement_sha']==placement and m['observed_workers']==4 and len(m['cpus'])==4 and set(m['max_abs'])=={'PP','PH','HP','HH'} and all(math.isfinite(x) for x in m['max_abs'].values())
        sig=Signal(j['rows'],j['cold_routes'],j['unique_cold'],128,4,*cal.values()); data=m['samples_us'];assert set(data)=={'PP','PH','HP','HH'} and all(len(v)>=100 and all(math.isfinite(x) and x>0 for x in v) for v in data.values())
        if j['split']=='tune':
            for mode in ('P','H'):samples.append(dict(split='tune',verified_output=True,actual_backend=mode,signal=vars(sig),fixture_sha=ident,layer=j['layer'],step=j['step'],samples_us=data[mode*2],measured_switch_us=m['switch_surcharge_us']['to_'+mode]))
        elif j['split']=='heldout':held.append((j,sig,data))
        else:raise ValueError('Unexpected split')
    assert len(source)==len(images)==1 and held and samples;table=freeze(samples);output.mkdir(exist_ok=False)
    contract=dict(split='tune',slots=128,backend='acl_sync_mmap',return_mode='H1',workers=4,table=table,calibration=cal,placement_sha=placement,image_sha=images.pop(),source_sha=source.pop());path=output/'cost-table.json';path.write_text(json.dumps(contract,sort_keys=True));policy=FrozenSelector(table);scored=[]
    for j,sig,data in held:
        # Equal fixed initial condition per fixture; score both previous branches.
        for prev in ('P','H'):
            choice,reason=policy.choose(sig,prev);t=lambda arm:statistics.median(data[prev+arm]);scored.append(dict(fixture=j['fixture_sha'],c=j['rows'],layer=j['layer'],prev=prev,choice=choice,reason=reason,P=t('P'),H=t('H'),chosen=t(choice)))
    def score(rs):
        tot=lambda k:sum(r[k] for r in rs);return dict(rows=len(rs),in_measured_bin=sum(r['reason']!='unmeasured' for r in rs),P_total_us=tot('P'),H_total_us=tot('H'),chosen_total_us=tot('chosen'),relative_to_best_fixed=min(tot('P'),tot('H'))/tot('chosen'))
    summary=dict(table_sha=hashlib.sha256(path.read_bytes()).hexdigest(),calibrated_bins=len(table),scores={str(c):score([r for r in scored if r['c']==c]) for c in (8,16)},combined=score(scored),heldout=scored,boundary='Counterfactual single-layer warm fixed-residency replay, excludes selector and model churn. Empty table cannot be deployed. Whole model G0-G6 still required.')
    (output/'heldout.json').write_text(json.dumps(summary,indent=2));return summary['combined']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path);p.add_argument('measurements',type=Path);p.add_argument('out',type=Path);a=p.parse_args();print(evaluate(a.plan,a.measurements,a.out))
