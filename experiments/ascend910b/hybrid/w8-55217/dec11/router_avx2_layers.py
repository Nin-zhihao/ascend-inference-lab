"""Time exact calibrated tensor/AVX2 quantization and complete H1 on the same real fixtures."""
import hashlib,json,random,statistics,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import torch,torch_npu
from service_cost_replay import layer_for
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor
from sglang.srt.hardware_backend.npu.moe.strata_cpu.w8_router_input import router_input_quant
from sglang.srt.hardware_backend.npu.moe.strata_cpu.router_quant_avx2 import Avx2RouterQuant


def main():
    torch.npu.set_device(0);torch.npu.config.allow_internal_format=True;torch.set_num_threads(1);root=Path('/probe');src=root/'costs.rPn7yt/plan';schedule=(src/'schedule.json').read_bytes();rank=(src/'ranks.json').read_bytes();assert hashlib.sha256(schedule).hexdigest()=='fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da' and hashlib.sha256(rank).hexdigest()=='a9b49ce0d99056bfcad68c0d45d71c1bc188744d6e76cb2da26c5ae16552d0e7';jobs=[j for j in json.loads(schedule)['measure'] if j['layer']==0];assert len(jobs)==12
    cpu=CpuInt8Executor('/model');simd=cpu.input_quant;assert isinstance(simd,Avx2RouterQuant);modes={'tensor':router_input_quant,'avx2':simd};rng=random.Random(15142)
    try:
        with ThreadPoolExecutor(1) as pool,Path('/results/samples.jsonl').open('x',buffering=1) as out:
            layer,restore=layer_for(0,json.loads(rank)['rankings']['0'],cpu,pool);layer.policy='H';layer.return_mode='H1';layer.joint=True
            for job in jobs:
                path=root/'route-fixtures-base.aybRML'/job['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==job['fixture_sha'];t=torch.load(path,weights_only=True);host_x=t['x'].contiguous();x=host_x.npu();top=SimpleNamespace(topk_ids=t['ids'].int().npu(),topk_weights=t['weights'].npu());expected=t['output'].npu();raw={s:{m:[] for m in modes} for s in ('quant','layer')}
                for rep in range(110):
                    order=list(modes);rng.shuffle(order);quant={};y={}
                    for m in order:
                        fn=modes[m];before=time.perf_counter_ns();quant[m]=fn(host_x);elapsed=(time.perf_counter_ns()-before)/1000
                        if rep>=10:raw['quant'][m].append(elapsed)
                        cpu.input_quant=fn;restore();torch.npu.synchronize();before=time.perf_counter_ns();y[m]=layer(x,top);torch.npu.synchronize();elapsed=(time.perf_counter_ns()-before)/1000
                        if rep>=10:raw['layer'][m].append(elapsed)
                    assert all(torch.equal(left,right) for left,right in zip(quant['tensor'],quant['avx2'],strict=True));assert torch.equal(y['tensor'],y['avx2']) and torch.allclose(y['avx2'],expected,atol=.01,rtol=.01)
                assert simd.fallbacks==0; print(json.dumps(dict(**job,raw_us=raw,p50_us={s:{m:statistics.median(v) for m,v in variants.items()} for s,variants in raw.items()},avx2_calls=simd.calls,actual_workers=cpu.affinity)),file=out)
    finally:cpu.pool.shutdown()

if __name__=='__main__':main()
