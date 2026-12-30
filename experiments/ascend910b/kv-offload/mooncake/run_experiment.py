"""在同一受限容器运行 master 和推理服务。"""
from pathlib import Path
import os,sys,fcntl,subprocess as sp,json,time,tempfile,shlex
os.chdir(Path(__file__).resolve().parent)
base=Path.cwd()
cell=json.loads(os.environ['MATRIX_CELL']) if 'MATRIX_CELL' in os.environ else None
project=base.parent if cell else base
board=project.parent/'strata-w8-55217'
model=project.parent/'strata-910b-migration-20261203/models/w8-canonical'
img='sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b'
docker=['sudo','-n','docker']
mode=sys.argv[1]
joint=mode in ('GM','G','GS','GMS')
mtp=mode in ('GM','GMS')
ssd=mode in ['ssd','E3','P0','P1','GS','GMS']
lock=(board/'service-qualification.WXjO1w/v2-board.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
(base/'evidence').mkdir(exist_ok=True)
out=Path(tempfile.mkdtemp(prefix=mode+'-',dir=base/'evidence'));print(out,flush=True)
(out/'before.txt').write_bytes(sp.check_output(['npu-smi','info']))
sp.run(['python3',board/'check_npu_idle.py',out/'before.txt'],check=True)
args=docker+['run','--pull=never','--network','none','--name','kv-'+out.name.lower(),'--memory','48g','--memory-swap','48g','--ulimit','memlock=-1:-1','--shm-size','8g',*[f'--device=/dev/{k}' for k in ['davinci0','davinci_manager','devmm_svm','hisi_hdc']],'-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-v',str(base)+':/exp:ro','-v',str(out)+':/out','-v',str(model)+':/model:ro','-e','OMP_NUM_THREADS=1','-e','HCCL_BUFFSIZE=512','-e','ASCEND_RT_VISIBLE_DEVICES=0','-e','PYTORCH_NPU_ALLOC_CONF=expandable_segments:True','-e','PYTHONHASHSEED=0','--entrypoint','/bin/bash']
if cell: args.append('--cpuset-cpus=0-7,12-31')
master='mooncake_master --port=50088 --rpc_address=127.0.0.1 --client_ttl=120 --promotion_on_hit=false --eviction_ratio=0.1 --eviction_high_watermark_ratio=0.5'
if 'LEASE_MS' in os.environ:
    master+=' --default_kv_lease_ttl='+str(int(os.environ['LEASE_MS']))
if ssd:
    if os.getenv('COLD_FILES')=='1':args+=['-e','COLD_FILES=1']
    if os.getenv('FAST_FLUSH')=='1':
        args+=['-e','MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=1','-e','MC_STORE_CLIENT_METRIC=1','-e','MC_STORE_CLIENT_METRIC_INTERVAL=2']
    disk=project/'ssd';disk.mkdir(exist_ok=True)
    used=int(sp.check_output(['sudo','-n','du','-sB1',disk]).split()[0]);cap=min(1 if mode=='ssd' else 7,(31*2**30-used)//2**30)*2**30
    if cell:
        import shutil
        cap=min(96*2**30,126*2**30-used)
        if shutil.disk_usage(project).free<cap+10*2**30:raise RuntimeError('磁盘余量不足')
        cell.update(ssd_bytes=cap,old_bytes=used)
    if cap<2**30:raise RuntimeError('磁盘预算不足')
    if joint:
        # 使用本次容器的临时可写层，停止后由 Docker 回收，保留全部原始证据。
        if not cell:cap=2688*2**20
        if not cell and used+cap>31.5*2**30:raise RuntimeError('历史缓存占用过高')
        args+=['--rm','-e','MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES='+str(cap)]
    else:
        sub=disk/out.name;sub.mkdir();args+=['-v',str(sub)+':/kv']
    buffer_mib=int(os.getenv('SSD_MIB','1024'))
    if cell:
        # 64K 的单次 SSD 批读取超过 1 GiB。仅为长上下文调整暂存空间，主存池和容器预算不变。
        minimum={65536:2048,131072:3072}.get(cell['tokens'],1024)
        buffer_mib=int(cell.get('ssd_buffer_mib',max(buffer_mib,minimum)))
        if not 0<buffer_mib<=cell['kv_mib']:raise ValueError('SSD 读写缓冲超过 KV 预算')
        cell['ssd_buffer_mib']=buffer_mib
    for k,v in dict(TOTAL_SIZE_LIMIT_BYTES=cap,BUCKET_MAX_TOTAL_SIZE=cap,BUCKET_EVICTION_POLICY='lru',LOCAL_BUFFER_SIZE_BYTES=buffer_mib*2**20).items():
        args+=['-e',f'MOONCAKE_OFFLOAD_{k}={v}']
    master+=' --enable_offload=true --offload_on_evict=true --offload_force_evict=false'
if mode in ('ssd','probe'):
    cmd='set -e\n'+master+' >/out/master.log 2>&1 &\nsleep 2\nexec timeout -k 20 550 python3 -u /exp/probe.py '+mode
else:
    if os.getenv('CHECK_ONLY'):args+=['-e','VLLM_SERVER_DEV_MODE=1']
    assert joint or mode in ('E1','E2','E3','P0','P1','CPU')
    if joint:args+=['-e','WARM_C4=1']
    if joint or mode in ('P0','P1'):img='kv-moon:prefetch'
    if os.getenv('TRACE_KEYS')=='1':
        assert mode=='P1'
        target='/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py'
        source=sp.check_output(docker+['run','--rm','--network','none','--entrypoint','cat',img,target],text=True)
        sp.run(['python3','trace_keys.py',str(out/'traced_backend.py')],input=source,text=True,check=True)
        args+=['-v',str(out/'traced_backend.py')+':'+target+':ro']
    cmd='set -e\n'
    opts=['vllm','serve','/model','--host','127.0.0.1','--port','18082','--served-model-name','/model','--tensor-parallel-size','1','--quantization','ascend','--max-model-len','16384','--max-num-seqs','4','--max-num-batched-tokens','4096','--enable-prefix-caching','--mamba-cache-mode','align','--seed','42','--cudagraph-metrics','--compilation-config',json.dumps(dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=[1,2,3,4])),'--kv-cache-memory-bytes',str(int(os.getenv('KV_MIB','1280'))*2**20)]
    if mtp:
        opts[opts.index('--compilation-config')+1]=json.dumps(dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=[3,6,9,12]))
        opts+=['--speculative-config',json.dumps(dict(method='qwen3_5_mtp',num_speculative_tokens=2,enforce_eager=True))]
    if cell:
        assert mode==cell['arm'] and joint
        step=3 if mtp else 1
        opts[opts.index('--max-model-len')+1]='135168'
        opts[opts.index('--max-num-seqs')+1]=str(cell['server'])
        opts[opts.index('--compilation-config')+1]=json.dumps(dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=[step*i for i in range(1,cell['server']+1)]))
        img='sha256:f886fd10bea4c5d91e1cfcced1598863b3a68a5b02118726cc43b171bc89acdc'
        if not ssd:args+=['--rm']
        (out/'cell.json').write_text(json.dumps(cell,indent=2))
    if mode not in ('E1','G','GM'):
        pool=int(os.getenv('POOL_GIB','4'))
        cfg=dict(metadata_server='P2PHANDSHAKE',protocol='ascend',device_name='',master_server_address='127.0.0.1:50088',global_segment_size=f'{pool}GB',prefer_alloc_in_same_node=True,enable_ssd_offload=ssd,ssd_offload_path='/kv')
        if 'LOCAL_MIB' in os.environ:cfg['local_buffer_size']=int(os.environ['LOCAL_MIB'])*2**20
        if mode in ('P0','P1','GS','GMS'):
            # 两组显式传相同的默认冷却值，强制走同一套词典初始化和独立传输引擎。
            cfg.update(enable_ssd_prefetch=mode=='P1' or bool(cell and cell.get('prefetch')),ssd_prefetch_cooldown_sec=5)
        (out/'mooncake.json').write_text(json.dumps(cfg,indent=2));args+=['-e','MOONCAKE_CONFIG_PATH=/out/mooncake.json','-e','VLLM_HOST_IP=127.0.0.1']
        cmd+=master+' >/out/master.log 2>&1 &\nsleep 2\n'
        opts+=['--kv-transfer-config',json.dumps(dict(kv_connector='AscendStoreConnector',kv_role='kv_both',kv_load_failure_policy='fail',kv_connector_extra_config=dict(backend='mooncake',lookup_rpc_port='0',load_async=False)))]
    cmd+='exec '+shlex.join(opts)
    args+=['-d',img,'-lc',cmd]
    (out/'command.json').write_text(json.dumps(args,indent=2))
    cid=sp.check_output(args,text=True).strip();(out/'cid').write_text(cid);print(cid,flush=True)
    stream=(out/'live.log').open('w') if joint else None
    follower=sp.Popen(docker+['logs','-f',cid],stdout=stream,stderr=sp.STDOUT) if joint else None
    try:
        sp.run(['python3','monitor.py',str(out),cid],check=True)
    finally:
        with (out/'server.log').open('w') as f:sp.run(docker+['logs',cid],stdout=f,stderr=sp.STDOUT)
        sp.run(docker+['stop','-t','25',cid]);(out/'after.txt').write_bytes(sp.check_output(['npu-smi','info']))
        if follower:
            follower.wait(timeout=30);stream.close()
            if (out/'server.log').stat().st_size<512:(out/'server.log').write_bytes((out/'live.log').read_bytes())
    sys.exit(0)
args += [img,'-lc',cmd]
(out/'command.json').write_text(json.dumps(args,indent=2))
with (out/'server.log').open('x') as log: rc=sp.run(args,stdout=log,stderr=sp.STDOUT).returncode
(out/'after.txt').write_bytes(sp.check_output(['npu-smi','info']))
(out/'exit').write_text(str(rc));print((out/'server.log').read_text(errors='replace')[-1400:]);sys.exit(rc)
