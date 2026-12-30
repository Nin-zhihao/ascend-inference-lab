import sys,subprocess as sp,time,json,os
from pathlib import Path
root=Path(__file__).resolve().parent
mode,ref=sys.argv[1:3];goal=sys.argv[3] if len(sys.argv)>3 else '128'
proc=sp.Popen(['python3','-u',str(root/'run_experiment.py'),mode],stdout=sp.PIPE,text=True)
out=Path(proc.stdout.readline().strip());print(out,flush=True);assert out.parent==root/'evidence'
cid=proc.stdout.readline().strip();assert len(cid)==64
ex=['sudo','-n','docker','exec',cid]
try:
    for n in range(240):
        if proc.poll() is not None:raise RuntimeError('服务启动失败')
        if sp.run(ex+['curl','-sf','--max-time','3','http://127.0.0.1:18082/health'],stdout=sp.DEVNULL).returncode==0:break
        time.sleep(5)
    else:raise TimeoutError('等待服务超时')
    logs=sp.check_output(['sudo','-n','docker','logs',cid],stderr=sp.STDOUT).decode(errors='replace')
    if mode in ('G','GS','GM','GMS'):
        assert 'NPU KV cache size:' in logs
        with (out/'bench.log').open('x') as log:
            sp.run(ex+['python3','-u','/exp/benchmark.py',ref,goal],check=True,stdout=log,stderr=sp.STDOUT,timeout=1200)
        rows=list(map(json.loads,(out/goal/'requests.jsonl').read_text().splitlines()))
        assert len(rows)==24 and all(r['correct'] for r in rows)
        time.sleep(11)
        sys.exit(0)
    assert 'NPU KV cache size: 43,690 tokens' in logs
    if mode=='P1' and ('prefetch has no effect' in logs or 'does not support ExistOptions' in logs or 'has no config-dict overload' in logs):raise RuntimeError('预取回退')
    if ref=='self':ref=out.name
    if os.getenv('TRACE_KEYS')=='1':
        with (out/'trace.log').open('x') as log:sp.run(ex+['python3','-u','/exp/trace_keys.py',ref,'run'],check=True,stdout=log,stderr=sp.STDOUT,timeout=450)
        sys.exit(0)
    if os.getenv('FRESH_CHECK')=='1':
        assert mode=='E2' and os.getenv('CHECK_ONLY')
        with (out/'verify.log').open('x') as log:sp.run(ex+['python3','-u','/exp/verify_accuracy.py',ref,'fresh'],check=True,stdout=log,stderr=sp.STDOUT,timeout=300)
        sys.exit(0)
    with (out/'bench.log').open('x') as log:sp.run(ex+['python3','-u','/exp/benchmark.py',ref,goal],check=True,stdout=log,stderr=sp.STDOUT,timeout=1200)
    rows=list(map(json.loads,(out/goal/'requests.jsonl').read_text().splitlines()));assert len(rows)==24 and all(x['correct'] for x in rows)
    if goal=='1024' and mode=='P0':
        with (out/'matched.log').open('x') as log:sp.run(ex+['python3','-u','/exp/verify_accuracy.py',ref,'matched'],check=True,stdout=log,stderr=sp.STDOUT,timeout=400)
    if goal=='128':
        with (out/'verify.log').open('x') as log:sp.run(ex+['python3','-u','/exp/verify_accuracy.py',ref],check=True,stdout=log,stderr=sp.STDOUT,timeout=900)
finally:
    (out/'finish').touch();print('exit',proc.wait(timeout=100),flush=True)
