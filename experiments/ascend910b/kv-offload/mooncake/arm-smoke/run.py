"""arm-lab: run a bounded GMS recovery check, independent of x86 launchers."""
import os, fcntl, json, re, shlex, shutil, subprocess as sp, tempfile, time
from pathlib import Path

root = Path(__file__).resolve().parent
model = Path.home()/'.cache/modelscope/models/Eco-Tech--Qwen3.6-35B-A3B-w8a8/snapshots/master'
lock = (root.parent/'arm-board.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
docker = ['sudo','-n','docker']
image = sp.check_output(docker+['inspect','-f','{{.Id}}','kv-moon:arm314'],text=True).strip()
assert model.is_dir() and shutil.disk_usage(root).free > 20*2**30
assert 'No running processes found in NPU 3' in sp.check_output(['npu-smi','info'],text=True)
matrix=root.parent/'long-v2'
cell=None
if os.getenv('ARM_CELL'):
    cell=next(c for c in json.loads((matrix/'configs/matrix.json').read_text()) if c['id']==os.environ['ARM_CELL'])
    assert cell['arm'] in ('GM','GMS') and not os.getenv('NO_MTP') and not os.getenv('NO_KV')
    assert cell['stage'] in ('E2','E3','E5') and cell['scenario']=='S3'
    cell['check']=bool(cell.get('check') and cell['arm']=='GMS')
    if cell['arm']=='GMS' or os.getenv('ARM_REF'):

        ref=Path(os.environ['ARM_REF']).resolve()
        assert ref.parent==root
        source=json.loads((ref/'cell.json').read_text())
        assert source['arm']=='GM' and all(source[k]==cell[k] for k in ('stage','tokens','sessions','output','first','follow','server','kv_mib','groups','offset','gap','order'))
        assert json.loads((ref/'summary.json').read_text())['errors']==[]
        cell['reference']='/reference'
        cell['reference_run']=ref.name
no_kv=cell['arm']=='GM' if cell else bool(os.getenv('NO_KV'))
ssd_gib=int(os.getenv('ARM_SSD_GIB','8'))
if ssd_gib != 8 and (not cell or no_kv or (cell['tokens'],ssd_gib) not in {(16384,24),(65536,48),(32768,24),(131072,48)}):
    raise ValueError('unsupported ARM SSD budget')
buffer_gib=int(os.getenv('ARM_SSD_BUFFER_GIB','1'))
if buffer_gib != 1 and (ssd_gib,buffer_gib) != (48,2) and (ssd_gib,buffer_gib) != (48,4):
    raise ValueError('unsupported ARM SSD buffer')
if cell: cell['ssd_buffer_gib']=0 if no_kv else buffer_gib
cap=ssd_gib*2**30
if not no_kv and shutil.disk_usage(root).free < cap+12*2**30:
    raise RuntimeError('insufficient free space for SSD budget')
if cell: cell['ssd_limit_gib']=0 if no_kv else ssd_gib
out = Path(tempfile.mkdtemp(dir=root,prefix=cell['id']+'-' if cell else 'GMS-'))
if cell: (out/'cell.json').write_text(json.dumps(cell))
print(out,flush=True)
config = dict(metadata_server='P2PHANDSHAKE',protocol='ascend',device_name='',master_server_address='127.0.0.1:50088',global_segment_size='6GB',prefer_alloc_in_same_node=True,enable_ssd_offload=True,ssd_offload_path='/kv',local_buffer_size=64*2**20,enable_ssd_prefetch=False,ssd_prefetch_cooldown_sec=5)
(out/'mooncake.json').write_text(json.dumps(config,indent=2))
env=dict(OMP_NUM_THREADS=1,HCCL_BUFFSIZE=512,ASCEND_RT_VISIBLE_DEVICES=0,PYTORCH_NPU_ALLOC_CONF='expandable_segments:True',PYTHONHASHSEED=0,MOONCAKE_CONFIG_PATH='/out/mooncake.json',VLLM_HOST_IP='127.0.0.1',MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES=cap,MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=cap,MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=cap,MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY='lru',MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=buffer_gib*1024**3,MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=1,MC_STORE_CLIENT_METRIC=1,MC_STORE_CLIENT_METRIC_INTERVAL=2,COLD_FILES=0 if no_kv else 1,WARM_C4=1)
args=docker+['run','--rm','-d','--network','none','--name','arm-'+out.name.lower(),'--memory','48g','--memory-swap','48g','--ulimit','memlock=-1:-1','--shm-size','8g']
args += ['--device=/dev/'+n for n in ['davinci3','davinci_manager','devmm_svm','hisi_hdc']]
for src,dst in [(model,'/model:ro'),(out,'/out'),(root.parent/'long-v2','/exp:ro'),(root/'sessions.json','/input.json:ro'),(root/'smoke.py','/smoke.py:ro'),('/usr/local/Ascend/driver','/usr/local/Ascend/driver:ro')]:
    args.extend(['-v',f'{src}:{dst}'])
if cell and cell.get('reference'):
    args.extend(['-v',f'{ref}:/reference:ro'])
if cell and cell['check']: env['VLLM_SERVER_DEV_MODE']=1
for k,v in env.items(): args.extend(['-e',f'{k}={v}'])
master='mooncake_master --port=50088 --rpc_address=127.0.0.1 --client_ttl=120 --promotion_on_hit=false --eviction_ratio=0.1 --eviction_high_watermark_ratio=0.5 --default_kv_lease_ttl=2000 --enable_offload=true --offload_on_evict=true --offload_force_evict=false'
opts='vllm serve /model --host 127.0.0.1 --port 18082 --served-model-name /model --tensor-parallel-size 1 --quantization ascend --max-model-len 16384 --max-num-seqs 4 --max-num-batched-tokens 4096 --enable-prefix-caching --mamba-cache-mode align --seed 42 --cudagraph-metrics --kv-cache-memory-bytes 2415919104'.split()
opts += ['--shutdown-timeout','20']
if not os.getenv('NO_MTP'):
    opts += ['--speculative-config',json.dumps(dict(method='qwen3_5_mtp',num_speculative_tokens=2,enforce_eager=True))]
opts += ['--compilation-config',json.dumps(dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=([1,2,3,4] if os.getenv('NO_MTP') else [3,6,9,12])))]
if cell:
    for flag,value in [('--max-model-len',135168),('--max-num-seqs',cell['server']),('--kv-cache-memory-bytes',cell['kv_mib']*2**20)]:
        opts[opts.index(flag)+1]=str(value)
    opts[-1]=json.dumps(dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=list(range(3,3*cell['server']+1,3))))
if not no_kv:
    opts += ['--kv-transfer-config',json.dumps(dict(kv_connector='AscendStoreConnector',kv_role='kv_both',kv_load_failure_policy='fail',kv_connector_extra_config=dict(backend='mooncake',lookup_rpc_port='0',load_async=False)))]
startup = '' if no_kv else master+' >/out/master.log 2>&1 &\nsleep 2\n'
args+=['--entrypoint','/bin/bash',image,'-lc',startup+'exec timeout '+('10800 ' if cell and cell['groups']>1 else '4200 ')+shlex.join(opts)]
(out/'command.json').write_text(json.dumps(args,indent=2))
(root/'smoke.py').write_text((root.parent/'long-v2/benchmark.py').read_text().replace('/exp/sessions.json','/input.json'))
cid=sp.check_output(args,text=True).strip()
log=None
try:
    log=sp.Popen(docker+['logs','-f',cid],stdout=(out/'server.log').open('w'),stderr=sp.STDOUT)
    mem=Path('/sys/fs/cgroup/memory/docker')/cid
    client=None
    for step in range(4800 if cell and cell['groups']>1 else 1800 if cell else 840):
        h=sp.check_output(['npu-smi','info'],text=True)
        status=re.search(r'\|\s*3\s+910B4-1\s*\|\s*(\w+)\s*\|\s*[\d.]+\s+(\d+)',h)
        if not status or status[1]!='OK' or int(status[2])>=95: raise RuntimeError(h)
        used=int((mem/'memory.usage_in_bytes').read_text())
        size=sp.run(docker+['exec',cid,'du','-sB1','/kv'],capture_output=True,text=True)
        disk=int(size.stdout.split()[0]) if size.returncode==0 else None
        if (disk or 0)>cap+128*2**20 or shutil.disk_usage(root).free<10*2**30: raise RuntimeError('SSD budget')
        stats={}
        if cell:
            m=dict(line.split() for line in (mem/'memory.stat').read_text().splitlines())
            stats={'memory.current':used,'memory.swap.current':int(m.get('total_swap',0)),'anon':int(m['total_rss']),'file':int(m['total_cache']),'io':''}
            with (out/'disk.jsonl').open('a') as f: print(json.dumps([time.monotonic(),disk or 0]),file=f)
        with (out/'resources.jsonl').open('a') as f:
            print(json.dumps(dict(**stats,time=time.monotonic(),memory=used,temperature=int(status[2]),ssd=disk,hbm=int(re.search(r'(\d+)\s*/\s*65536',h)[1]),nvme=Path('/sys/block/nvme0n1/stat').read_text())),file=f)
        if client is None and step%2==0 and sp.call(docker+['exec',cid,'curl','-sf','--max-time','3','http://127.0.0.1:18082/health'],stdout=sp.DEVNULL)==0:
            script=['/exp/matrix_client.py'] if cell else ['/smoke.py','/out','128']
            client=sp.Popen(docker+['exec',cid,'python3','-u']+script,stdout=(out/'bench.log').open('w'),stderr=sp.STDOUT)
        if client and client.poll() is not None:
            if client.returncode: raise RuntimeError('benchmark failed')
            time.sleep(10)
            rows=[json.loads(line) for line in sp.check_output(docker+['exec',cid,'cat',*([f'/out/group-{i}/requests.jsonl' for i in range(cell['groups'])] if cell else ['/out/128/requests.jsonl'])],text=True,encoding='utf-8').splitlines()]
            health=sp.call(docker+['exec',cid,'curl','-sf','--max-time','5','http://127.0.0.1:18082/health'],stdout=sp.DEVNULL)
            state=json.loads(sp.check_output(docker+['inspect','-f','{{json .State}}',cid]))
            expected=cell['sessions']*cell['groups']*2 if cell else 24
            passed=sum(r['correct'] and not r.get('other_codes') and len(r['ids'])==r['goal'] for r in rows)
            record=dict(requests=len(rows),passed=passed,healthy=health==0,running=state['Running'],oom=state['OOMKilled'],time=time.time())
            (out/'before-stop.json').write_text(json.dumps(record,indent=2))
            print(record,flush=True)
            if health or not state['Running'] or state['OOMKilled'] or passed!=expected or len(rows)!=expected:
                raise RuntimeError('pre-stop validation failed')
            break
        time.sleep(2)
    else: raise TimeoutError()
finally:
    stopped=sp.run(docker+['stop','-t','45',cid])
    if log is not None: log.wait(timeout=15)
    stopped.check_returncode()


if cell:
    code="from matrix_stats import summarize; from pathlib import Path; import json,sys; r=summarize(Path(sys.argv[1])); r['read_mib']=None; print(json.dumps(r))"
    with (out/'summary.json').open('x') as f:
        result=sp.check_output(docker+['run','--rm','--network','none','-v',f'{matrix}:/exp:ro','-v',f'{out}:/{out.name}','-w','/exp','--entrypoint','python3',image,'-c',code,'/'+out.name],text=True)
        print(result,file=f)
    print(result,flush=True)
