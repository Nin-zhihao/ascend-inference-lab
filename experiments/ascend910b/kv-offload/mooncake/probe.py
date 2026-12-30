"""用同一 Ascend 传输引擎验证内存、设备及文件恢复。"""
import time,sys,os,json
from pathlib import Path
from importlib.metadata import version
for pkg in ('vllm','vllm-ascend','torch','torch-npu','mooncake-transfer-engine'):
    try: print(pkg,version(pkg))
    except Exception: pass
print(Path('/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info').read_text().splitlines()[1])
import torch,torch_npu
torch.npu.set_device(0)
from mooncake.engine import TransferEngine
from mooncake.store import MooncakeDistributedStore
ip='127.0.0.1'
te=TransferEngine()
ret=te.initialize(ip,'P2PHANDSHAKE','ascend','')
print('initialize',ret)
assert ret==0
store=MooncakeDistributedStore()
ssd='ssd' in sys.argv
ret=store.setup(ip+':'+str(te.get_rpc_port()),'P2PHANDSHAKE',1<<30,16<<20,'ascend','',ip+':50088',engine=te.get_engine(),**({'enable_ssd_offload':True,'ssd_offload_path':'/kv'} if ssd else {}))
print('setup',ret)
assert ret==0
size=4<<20
raw=os.urandom(size)
t=time.perf_counter()
assert store.put('host',raw)==0
assert store.get('host')==raw
print('host_roundtrip_ms',1000*(time.perf_counter()-t))
buf=torch.frombuffer(bytearray(raw),dtype=torch.uint8).npu()
torch.npu.synchronize()
ptr=buf.data_ptr()
print('registering NPU')
assert te.register_memory(ptr,size)==0
for key in ['npu']:
    t=time.perf_counter();ret=store.put_from(key,ptr,size);print('put_from',ret,1000*(time.perf_counter()-t));assert ret==0
    buf.zero_();torch.npu.synchronize();t=time.perf_counter();ret=store.get_into(key,ptr,size);torch.npu.synchronize();print('get_into',ret,1000*(time.perf_counter()-t));assert bytes(buf.cpu().numpy())==raw
print('npu_exact',size)
if ssd:
    for j in range(175):
        buf[0]=j;torch.npu.synchronize()
        rc=store.put_from(f'cold{j}',ptr,size)
        if rc:print('fill stopped',j,rc);break
    for attempt in range(4):
        time.sleep(10)
        keys=[f'cold{i}' for i in range(j)]
        replicas=store.batch_get_replica_desc(keys)
        if not attempt:print('replicas',str(replicas)[:300])
        pairs=replicas.items() if isinstance(replicas,dict) else zip(keys,replicas)
        disk=[k for k,v in pairs if any(x.is_local_disk_replica() for x in v) and not any(x.is_memory_replica() for x in v)]
        if disk:break
    print('disk_only',len(disk));assert disk
    buf.zero_();torch.npu.synchronize();r=store.get_offload_rpc_read_count();t=time.perf_counter();ret=store.get_into(disk[0],ptr,size);torch.npu.synchronize();print('ssd_get',ret,1000*(time.perf_counter()-t),store.get_offload_rpc_read_count()-r);assert ret==size and bytes(buf.cpu().numpy())==bytes([int(disk[0][4:])])+raw[1:]
te.unregister_memory(ptr)
store.close()
print('probe passed')
