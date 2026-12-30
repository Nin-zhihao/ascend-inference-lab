"""仅获取完成单元的结构化结果，原始日志和输入保留在服务器。"""
import sys
import json
from pathlib import Path
import subprocess as sp
from matrix_report import export

ROOT=Path(__file__).resolve().parent/'long-v2'
REMOTE='labuser@x86-lab.invalid'
QUERY="""cd workspace/kv-mooncake-910b/long-v2 && taskset -c 0-7,12-31 python3 -B - %s <<'PY'
import json,pathlib,hashlib,sys,re
base=pathlib.Path('evidence')
safe_only=sys.argv[1]=='safe'
files=sorted(pathlib.Path('results').glob('*.json'))
if safe_only:
    files=sorted(base.glob('*/result.json'))
for f in files:
    row=json.loads(f.read_text())
    out=base/row['run']
    if safe_only:
        if not row['id'].endswith('-safe-r1'):continue
        assert '--cpuset-cpus=0-7,12-31' in json.loads((out/'command.json').read_text())
        readings=[json.loads(line) for line in (out/'resources.jsonl').read_text().splitlines()]
        row['peak_temperature_c']=max((r['temperature_c'] for r in readings if 'temperature_c' in r),default=None)
        log=(out/'server.log').read_text(errors='replace')
        if row['arm']=='GMS':
            alloc=re.search(r'AlignedClientBufferAllocator: allocated (\\d+) bytes',log)
            row['ssd_buffer_mib']=int(alloc[1])//2**20 if alloc else None
        folder=out/'group-0'
        history=json.loads((folder/'history.json').read_text())
        row['history_sha']=hashlib.sha256(json.dumps(history,sort_keys=True).encode()).hexdigest()
        rows=[json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()]
        row['all_zero_follow']=[r['id'] for r in rows if r['phase']=='follow' and set(r['ids'])=={0}]
        failed=set(re.findall(r'KV load failed for hybrid request ([^ .]+)',log))
        row['failed_follow']=[r['id'] for r in rows if r['phase']=='follow' and any(x.startswith(r['request_id']) for x in failed)]
        row['read_errors']=log.count('Failed to load blocks')
        row['overflow_batches']=log.count('Failed to allocate batch objects')
        if row['read_errors'] or failed or 'SSD read failed for key' in log or 'BUFFER_OVERFLOW' in log:
            row.update(performance_valid=False,restored=None,reuse=None,invalid_reason='外部缓存读取失败，涉及续问数：'+str(len(row['failed_follow']))+'，全零续问数：'+str(len(row['all_zero_follow'])))
        elif row['errors'] or row['all_zero_follow']:
            row.update(performance_valid=False,invalid_reason='请求校验失败，全零续问数量：'+str(len(row['all_zero_follow'])))
    print(json.dumps([row,{k:json.loads((out/k).read_text()) for k in ['groups.json','quality.json'] if (out/k).exists()}]))
PY"""


def pull(safe_only=False):
    root=ROOT/'safe-r1' if safe_only else ROOT
    query=QUERY % ('safe' if safe_only else 'all')
    rows=[]
    for line in sp.check_output(['ssh','-n','-o','BatchMode=yes',REMOTE,query],timeout=45,encoding='utf8').splitlines():
        r,details=json.loads(line)
        folder=root/r['run']
        if not folder.resolve().is_relative_to(root.resolve()):raise ValueError(r['run'])
        folder.mkdir(exist_ok=True,parents=True)
        for name,obj in {'result.json':r,**details}.items():
            if name not in ('result.json','groups.json','quality.json'):raise ValueError(name)
            (folder/name).write_text(json.dumps(obj,indent=2),encoding='utf8')
        if r['stage'] not in ('smoke','capacity','freeze'):rows.append(r)
    if rows:export(rows,root)
    print('已汇总正式单元',len(rows))


if __name__=='__main__':
    if sys.argv[1:]==['--safe']:pull(True)
    elif len(sys.argv)==1:pull()
    else:
        pid=int(sys.argv[1])
        cmd=f'cd workspace/kv-mooncake-910b/long-v2 && tail --pid={pid} -q -n +1 -f *.log'
        with sp.Popen(['ssh','-n','-o','BatchMode=yes','-o','ServerAliveInterval=30',REMOTE,cmd],stdout=sp.PIPE,encoding='utf8') as log:
            for line in log.stdout:
                print(line.rstrip(),flush=True)
                if line.startswith(('E1-', 'E2-', 'E3-', 'E4-', 'E5-')) and len(line.split())==2:
                    try:pull()
                    except Exception as exc:print(repr(exc),flush=True)
        pull()
