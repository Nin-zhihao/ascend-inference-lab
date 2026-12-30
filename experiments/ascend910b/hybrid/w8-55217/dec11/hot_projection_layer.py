"""Calibrated H1: compressed eager vs fixed eager vs captured fixed hot projection."""
import hashlib,json,random,statistics,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch,torch_npu
from service_cost_replay import layer_for
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor


def main():
    torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    root=Path('/probe');base=root/'costs.rPn7yt/plan';cfg=base/'schedule.json';rank=base/'ranks.json'
    assert hashlib.sha256(cfg.read_bytes()).hexdigest()=='fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da'
    assert hashlib.sha256(rank.read_bytes()).hexdigest()=='a9b49ce0d99056bfcad68c0d45d71c1bc188744d6e76cb2da26c5ae16552d0e7'
    jobs=[j for j in json.loads(cfg.read_bytes())['measure'] if j['split']=='tune' and j['layer']==0]
    assert len(jobs)==6;hot=json.loads(rank.read_bytes())['rankings']['0'];rng=random.Random(88712)
    cpu=CpuInt8Executor('/model');modes=('compact','fixed','graph')
    try:
        with ThreadPoolExecutor(1) as dispatch,(Path('/results')/'raw.jsonl').open('x',buffering=1) as out:
            layer,restore=layer_for(0,hot,cpu,dispatch);layer.policy='H';layer.return_mode='H1';layer.joint=True
            fixtures=[]
            for job in jobs:
                path=root/'route-fixtures-base.aybRML'/job['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==job['fixture_sha'];t=torch.load(path,weights_only=True);ids=t['ids'].int();assert (~torch.isin(ids,torch.tensor(hot[:128]))).sum().item()==job['cold_routes']>0
                fixtures.append((job,t['x'].npu(),SimpleNamespace(topk_ids=ids.npu(),topk_weights=t['weights'].npu()),t['output'].npu()))
            layer.hot_cache={};initial_allocated=torch.npu.memory_allocated();samples={j['file']:{k:[] for k in modes} for j in jobs}
            for rep in range(110):
                order=list(fixtures);rng.shuffle(order)
                for job,x,top,expected in order:
                    arms=list(modes);rng.shuffle(arms);values={}
                    for mode in arms:
                        restore();layer.hot_mode=mode;torch.npu.synchronize();begin=time.perf_counter_ns()
                        value=layer(x,top);torch.npu.synchronize();elapsed=(time.perf_counter_ns()-begin)/1000
                        values[mode]=value.detach().cpu();assert torch.allclose(value,expected,atol=.01,rtol=.01),(job['file'],mode)
                        if rep>=10:samples[job['file']][mode].append(elapsed)
                    assert torch.equal(values['compact'],values['fixed']) and torch.equal(values['fixed'],values['graph']),job['file']
            for job in jobs:
                times=samples[job['file']];print(json.dumps(dict(**job,raw_us=times,p50_us={k:statistics.median(v) for k,v in times.items()},p95_us={k:float(np.percentile(v,95)) for k,v in times.items()})),file=out)
            assert set(layer.hot_cache)=={8,16};graphs={k:dict(capture_ms=v.capture_ms,replays=v.replays) for k,v in layer.hot_cache.items()};assert all(v['replays']==330 for v in graphs.values())
            Path('/results/summary.json').write_text(json.dumps(dict(graphs=graphs,allocator_bytes_before_warmup=initial_allocated,allocator_bytes_after=torch.npu.memory_allocated(),scope='Same fixed H1 placement, real routed inputs shuffled within each repetition; in-window CPU dispatch, hot projection, cold return and native ordered combine. ACL graph captures only NPU hot projections; no full-model or net-HBM claim.'),indent=2))
            from hot_projection_transfer import profile
            for c in (8,16):
                fixture=next(f for f in fixtures if f[0]['rows']==c)
                profile(layer,restore,fixture,Path('/results')/f'h1-transfer-c{c}')
    finally:cpu.pool.shutdown()


if __name__=='__main__':main()
