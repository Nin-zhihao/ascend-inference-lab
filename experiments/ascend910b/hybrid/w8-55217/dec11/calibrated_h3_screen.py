"""Screen CPU token-level combine against the calibrated same-process ordered H1 control."""
import hashlib,json,random,statistics,time
from pathlib import Path
import numpy as np
import torch


def screen(layer,restore,jobs,root,out):
    from types import SimpleNamespace
    rng=random.Random(7813)
    try:
        for job in jobs:
            f=root/'route-fixtures-base.aybRML'/job['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==job['fixture_sha'];t=torch.load(f,weights_only=True);x=t['x'].npu();ids=t['ids'].int();top=SimpleNamespace(topk_ids=ids.npu(),topk_weights=t['weights'].npu());expected=t['output'].npu();times={'H1':[],'H3':[]};deviation={};matches=None
            for rep in range(110):
                order=list(times);rng.shuffle(order);ys={}
                for arm in order:
                    layer.joint=arm=='H1';layer.return_mode=arm;restore();torch.npu.synchronize();start=time.perf_counter_ns();ys[arm]=layer(x,top);torch.npu.synchronize();us=(time.perf_counter_ns()-start)/1000
                    if rep>=10:times[arm].append(us)
                assert torch.isfinite(ys['H3']).all() and torch.equal(ys['H1'],expected),'calibrated control mismatch'
                if rep in (0,109):
                    a=ys['H1'].float();b=ys['H3'].float();diff=(a-b).abs();obs=dict(elems=int(diff.numel()),unequal=int(diff.count_nonzero()),max_abs=diff.max().item(),relative_l2=((b-a).norm()/a.norm().clamp_min(1e-12)).item(),within_1e_2=bool(torch.allclose(a,b,rtol=.01,atol=.01)));assert not deviation or obs==deviation;deviation=obs
            out.write(json.dumps(dict(**job,p50_us={k:statistics.median(v) for k,v in times.items()},p95_us={k:float(np.percentile(v,95)) for k,v in times.items()},raw_us=times,h3_vs_native_order=deviation,return_bytes={'H1':ids.numel()*x.shape[-1]*4,'H3':len(x)*x.shape[-1]*4},h3_extra_d2h_weights_bytes=ids.numel()*4,scope='Same W8 tables, decoded inputs and calibrated CPU arithmetic; H3 changes both hot-group aggregation and CPU weighted aggregation. Single-layer screening only.'))+'\n');out.flush()
    finally:layer.joint=True;layer.return_mode='H1'
