"""Upper bound on additional prefill transfer savings if expert-to-slot assignment were free."""
import hashlib,io,json,sys,tarfile
from collections import Counter
from pathlib import Path
from causal_cold_routes import ids_from_trace
from replay_prefill_handoff import placement
from dec11.prefill_reuse_plan import schedule


def analyze(archive,plan,baseline):
    raw=plan.read_bytes();assert hashlib.sha256(raw).hexdigest()=='5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f'
    slots=json.loads(raw)['slots'];previous=json.loads(baseline.read_bytes())['result'];out={}
    with tarfile.open(archive) as tar:
        rec=list(map(json.loads,tar.extractfile('actual-steps.jsonl')))
        for workload in previous:
            pre,=[r for r in rec if r['batch']==workload and r['mode']=='EXTEND'];tot=Counter();details=[]
            for layer,k in enumerate(slots):
                if k==256: continue
                name=f"{workload}.l{layer:02}.s{pre['step']:03}.pt";routes=ids_from_trace(io.BytesIO(tar.extractfile(name).read())).ravel().tolist();mid=len(routes)//16*8;first,second=routes[:mid],routes[mid:];owners=placement(first,k)[0];active=set(second);resident=set(owners)-{-1};counts=Counter(second)
                assert len(resident)<=k and len(active)>0
                fetched=schedule(owners,[counts[e] for e in range(256)],k)[0] if len(active)>k else len(active)
                at_least=len(active-resident);both=len(set(first))+fetched;floor=len(set(first))+at_least;assert 0<=at_least<=fetched
                ref,=[v for v in previous[workload]['layers'] if v['layer']==layer];assert ref['prefill_reuse']==both
                m=dict(layer=layer,slots=k,unique_second=len(active),valid_prior=len(resident),prior_active=len(active&resident),current_page_ins=both,floor_page_ins=floor,additional_avoidable=fetched-at_least)
                details.append(m);tot.update({key:m[key] for key in ('current_page_ins','floor_page_ins','additional_avoidable')})
            assert tot['current_page_ins']==previous[workload]['totals']['prefill_reuse'];out[workload]=dict(totals=tot,additional_MiB=tot['additional_avoidable']*3164160/2**20,maximum_additional_fraction=tot['additional_avoidable']/tot['current_page_ins'],layers=details)
    return dict(archive_sha=hashlib.sha256(archive.read_bytes()).hexdigest(),workloads=out,scope='Same initial published owners and same hypothetical split of one observed extend into two contiguous token-aligned halves. Lower bound on required weight reads, assuming current second-half experts can be processed in any order with flexible slots. Does not price activation permutation, actual kernel or subsequent decode. No new hardware or performance measurement.')

if __name__=='__main__':print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2))
