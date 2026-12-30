"""Fit two simple additive decode cost models on tune data; score once on held-out fixtures."""
import hashlib,json,sys
from pathlib import Path
import numpy as np


def report(p):
    raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=='1dc33e6b77866a73a54215a2ea57da5fba9d8cbd8bd4a731ca55190525e53794';rows=list(map(json.loads,raw.splitlines()));table={}
    for arm in ('mapped-graph','cpu-eager'):
        for n in (8,16):
            fit=[r for r in rows if r['rows']==n and r['split']=='tune'];held=[r for r in rows if r['rows']==n and r['split']=='heldout'];assert len(fit)==len(held)==15
            def arrays(group):
                X=[[1,r['unique_cold']]+([r['cold_routes']] if arm=='cpu-eager' else []) for r in group]; y=[r['p50_us'][arm] for r in group];return np.array(X),np.array(y)
            x,y=arrays(fit);xh,yh=arrays(held);beta,_,rank,_=np.linalg.lstsq(x,y,rcond=None);assert rank==len(beta);pred=xh@beta;err=pred-yh
            table[f'{arm}-C{n}']=dict(coefficients=beta.tolist(),heldout_median_abs_error_us=float(np.median(abs(err))),heldout_median_abs_pct=float(np.median(abs(err)/yh)*100),heldout_max_abs_pct=float(max(abs(err)/yh)*100),heldout_r2=float(1-np.sum(err**2)/np.sum((yh-yh.mean())**2)),
                equivalent_payload_GB_s=float(3164160/(1000*beta[1])) if arm=='mapped-graph' and beta[1]>0 else None,
                measured_and_predicted=[dict(fixture=r['fixture_sha'],observed_us=float(a),predicted_us=float(b)) for r,a,b in zip(held,yh,pred)])
    return dict(data_sha=hashlib.sha256(raw).hexdigest(),models=table,scope='OLS fit of per-fixture P50s on 15 tune fixtures for each C then evaluated on 15 disjoint held-out fixtures. Columns: intercept, unique cold experts; CPU also includes cold routes. Equivalent bandwidth uses full layer cost slope; it is not a raw DMA measurement. Report negative coefficients/errors without clipping; no online policy promotion.')

if __name__=='__main__':print(json.dumps(report(Path(sys.argv[1])),indent=2))
