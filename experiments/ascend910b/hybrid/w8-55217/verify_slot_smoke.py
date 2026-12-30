import json,re,sys
from pathlib import Path
root,plan,build=map(Path,sys.argv[1:]);slots=json.loads(plan.read_bytes())['slots'];summary={}
for line in (root/'order.txt').read_text().splitlines():
    arm,name=line.split();p=Path(name);info=json.loads((p/'container.json').read_bytes())[0];log=(p/'server.log').read_text();assert info['Image']==(build/'image.id').read_text().strip() and '--disable-cuda-graph' not in info['Config']['Cmd'][-1].split() and '--cuda-graph-bs-decode' in info['Config']['Cmd'][-1] and any(x=='STRATA_W8_PUBLISH_PREFILL=1' for x in info['Config']['Env']);taken={int(l):int(k) for l,k in re.findall(r'STRATA_STORE layer=(\d+) slots=(\d+) bytes=\d+ backend=acl_mapped_device',log)};v=[taken[l] for l in range(40)];assert v==(slots if arm=='adaptive' else [160]*40);observed=set(map(int,re.findall(r'Decode batch, #running-req: (\d+)[^\n]*?npu graph: True',log)));assert observed.issuperset({1,4,8,16}),observed
    b=json.loads((p/'batch-summary.json').read_bytes());assert len(b)==4 and all(z['success']==z['exact']==z['c'] for z in b);summary[arm]=dict(run=str(p),image=info['Image'],slots=v,total_slots=sum(v),actual_replay=sorted(observed),batch_exact=b)
assert set(summary)=={'uniform','adaptive'};print(json.dumps(summary,indent=2))
