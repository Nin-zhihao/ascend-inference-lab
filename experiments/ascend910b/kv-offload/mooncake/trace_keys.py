"""只用于单独的诊断容器。记录查询到读取的时间，并核对读取前的副本位置。"""
from pathlib import Path
import sys, json, time

def patch(target):
    source=sys.stdin.read()
    probes={
        '            return self.store.batch_is_exist(keys, self._prefetch_conf.options)':'''            import time
            start=time.monotonic_ns()
            result=self.store.batch_is_exist(keys, self._prefetch_conf.options)
            now=time.monotonic_ns()
            if not hasattr(self,'_trace_lookup'):self._trace_lookup={}
            for k,ok in zip(keys,result):
                if ok==1:self._trace_lookup[k]=start
            print('KVLOOKUP',start,now,len(keys),sum(v==1 for v in result),flush=True)
            return result''',
        '            res = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)':'''            import time
            import json
            start=time.monotonic_ns()
            lookup=getattr(self,'_trace_lookup',{})
            replicas=self.store.batch_get_replica_desc(keys)
            if not isinstance(replicas,dict):replicas=dict(zip(keys,replicas))
            states=[[round((start-lookup[k])/1e6,3) if k in lookup else None,any(v.is_memory_replica() for v in replicas.get(k,[])),any(v.is_local_disk_replica() for v in replicas.get(k,[])),sum(size)] for k,size in zip(keys,sizes)]
            before=time.monotonic_ns()
            res = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
            print('KVREAD',json.dumps(dict(start=start,probe_ms=(before-start)/1e6,read_ms=(time.monotonic_ns()-before)/1e6,states=states)),flush=True)'''}
    for old,new in probes.items():
        assert source.count(old)==1
        source=source.replace(old,new)
    compile(source,target,'exec');Path(target).write_text(source)

def run():
    from benchmark import call, snap, cold_files, send
    from verify_accuracy import score
    from analyze import delta
    from concurrent.futures import ThreadPoolExecutor
    out=Path('/out');ref=Path('/exp/evidence')/sys.argv[1];data=json.loads(Path('/exp/sessions.json').read_text());rows=list(map(json.loads,(ref/'128/requests.jsonl').read_text().splitlines()))
    def reset():
        for _ in range(20):
            time.sleep(.4)
            if json.load(call('/reset_prefix_cache?reset_external=false',{}))['success']:return
        raise RuntimeError('释放设备缓存失败')
    # 仅构造缓存压力，诊断开销不进入性能对照。
    for i in range(12):
        json.load(call('/v1/completions',dict(model='/model',prompt=data[i]['prefix'],max_tokens=16,temperature=0)))
        time.sleep(.35)
    time.sleep(7);cold_files(out/'cold.json');reset()
    start=time.monotonic_ns()
    jobs=[(data[i],'follow',data[i]['prefix']+rows[i]['ids']+data[i]['question'],32) for i in range(4)]
    with ThreadPoolExecutor(4) as pool:trial=list(pool.map(send,jobs))
    (out/'diagnostic.json').write_text(json.dumps(dict(start=start,end=time.monotonic_ns(),rows=trial)))
    assert all(x['correct'] for x in trial)
    for i,job in enumerate(jobs[:3]):
        prompt=job[2];reset()
        for kind in ('external','cold','local'):
            salt=None if kind=='external' else f'trace-{kind}-{i}'
            if kind=='local':
                assert hit>0
                json.load(call('/v1/completions',dict(model='/model',prompt=prompt[:hit+32],max_tokens=16,temperature=0,cache_salt=salt)))
            path=out/f'matched-{i}-{kind}'
            snap(path.with_suffix('.before'));s=score(prompt,rows[i+12]['ids'],salt);snap(path.with_suffix('.after'))
            d=delta(path.with_suffix('.before'),path.with_suffix('.after'))
            if kind=='external':hit=d['external_kv_transfer']
            path.with_suffix('.json').write_text(json.dumps(s));print(path,d,flush=True)
if __name__=='__main__':
    if sys.argv[2:]==['run']:run()
    else:patch(sys.argv[1])
