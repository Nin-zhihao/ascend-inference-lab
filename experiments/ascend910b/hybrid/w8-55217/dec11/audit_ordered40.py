"""Compare fixed-batch 40x128 outputs and actual model entry state in B0 vs graph gather."""
import json,sys,math
from pathlib import Path
from audit_g4_capacity import runtime_pools


def read(run):
    raw=[json.loads(s) for s in (run/'ordered40-outputs.jsonl').read_bytes().splitlines()]
    outputs={r['rid']:r for r in raw}; assert len(raw)==len(outputs)==40
    records=[json.loads(s) for s in (run/'ordered-steps.jsonl').read_bytes().splitlines()]
    modes=[json.loads(s) for s in (run/'modes.jsonl').read_bytes().splitlines()]
    assert len(records)==len(modes)>0
    trace={k:{} for k in outputs}; shape=[]
    for r,m in zip(records,modes,strict=True):
        assert r['mode']==m['mode'] and (r['mode']=='DECODE')==m['replayed']; shape.append([r['mode'],r['rids'],r['seq_lens'],r['req_slots']])
        for rid,pos,ids,scores in zip(r['rids'],r['seq_lens'],r['top2'],r['scores'],strict=True):
            assert rid in outputs and len(ids)==len(scores)==2 and all(math.isfinite(v) for v in scores);assert pos not in trace[rid];trace[rid][pos]=[ids,scores]
    assert all(set(range(1024,1152))<=set(x) for x in trace.values())
    return outputs,trace,shape


def inspect_tokens(outputs, traces):
    import hashlib
    result=dict(committed=0,top1=0,top2_ties=0,tied_second=0,not_in_recorded_top2=0)
    for rid,row in outputs.items():
        values=row['tokens']; assert len(values)==128 and row['sha']==hashlib.sha256(json.dumps(values).encode()).hexdigest()
        for i,token in enumerate(values):
            ids,scores=traces[rid][1024+i];assert len(set(ids))==2 and scores[0]>=scores[1]
            result['committed']+=1;result['top1']+=token==ids[0];result['top2_ties']+=scores[0]==scores[1];result['tied_second']+=scores[0]==scores[1] and token==ids[1];result['not_in_recorded_top2']+=token not in ids
    return result


def compare_scores(left,right,lt,rt):
    out=dict(shared_prefix_positions=0,identical_ids_and_scores=0,different_top1=0,different_top2_ids=0,different_scores_for_same_ids=0,largest_abs_score_difference_for_same_ids=0.)
    for rid in left:
        for pos,(a,b) in enumerate(zip(left[rid]['tokens'],right[rid]['tokens'],strict=True),start=1024):
            li,lv=lt[rid][pos];ri,rv=rt[rid][pos]
            out['shared_prefix_positions']+=1;out['identical_ids_and_scores']+=(li,lv)==(ri,rv);out['different_top1']+=li[0]!=ri[0];out['different_top2_ids']+=li!=ri
            if li==ri:
                out['different_scores_for_same_ids']+=lv!=rv
                out['largest_abs_score_difference_for_same_ids']=max(out['largest_abs_score_difference_for_same_ids'],*(abs(x-y) for x,y in zip(lv,rv)))
            if a!=b:break
    return out


def compare(a,b,require_equal_pools=True):
    left,lt,ls=read(a);right,rt,rs=read(b); assert left.keys()==right.keys()
    c=[json.loads((p/'container.json').read_bytes())[0] for p in (a,b)]
    assert [r['Image'][:19] for r in c]==['sha256:9bb457f08c8f','sha256:8f04d5fc236d'];assert c[0]['Config']['Cmd']==c[1]['Config']['Cmd'];pools=[runtime_pools((p/'server.log').read_text()) for p in (a,b)]
    if require_equal_pools and pools[0]!=pools[1]:raise ValueError(f'Actual pool sizes differ: {pools}')
    assert all(r['HostConfig']['Memory']==r['HostConfig']['MemorySwap']==48*2**30 and not r['State']['OOMKilled'] for r in c)
    diffs=[]; free=[]; parent=a.parent
    for role,run in [('base','same-c8-graph-base.eLatxi'),('gather','same-c8-graph-gather.jedgue')]:
        orig=[json.loads(s) for s in (parent/run/'cells/1024-128-c8/requests.jsonl').read_bytes().splitlines()]; assert len(orig)==40
        free.append({f"ordered40-{r['seq']:02}":r['ids_sha256'] for r in orig})
    for rid in sorted(left):
        x,y=left[rid]['tokens'],right[rid]['tokens']; i=next((i for i,(u,v) in enumerate(zip(x,y,strict=True)) if u!=v),None)
        if i is not None:
            pos=1024+i;diffs.append(dict(rid=rid,committed_position_1based=i+1,shared_prefix=i,left_token=x[i],right_token=y[i],b0_top2=lt[rid][pos],gather_top2=rt[rid][pos]))
    return dict(runs=[a.name,b.name],committed_evidence=dict(base=inspect_tokens(left,lt),gather=inspect_tokens(right,rt)),shared_prefix_top2=compare_scores(left,right,lt,rt),pools_by_arm=pools,equal_pools=pools[0]==pools[1],schedule_equal=ls==rs,forward_counts=[len(ls),len(rs)],equal_full_sequences=40-len(diffs),first_differences=diffs,original_open_arrival_equal=sum(free[0][k]==free[1][k] for k in left),same_engine_ordered_vs_original=dict(base=sum(left[k]['sha']==free[0][k] for k in left),gather=sum(right[k]['sha']==free[1][k] for k in left)),scope='Free generation: five ordered waves of eight independently identified prompts. Top2 at first divergence compared only for shared own token prefix; causal attribution to backend also requires equal batch schedule. This diagnostic is separate from teacher-forced G1 and uninstrumented throughput.')


if __name__=='__main__': print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))
