"""Compare a W8 candidate smoke run with the frozen resident eager reference."""
import argparse,json,re,zipfile,hashlib
from pathlib import Path
import numpy as np


def tensor(file):
    with zipfile.ZipFile(file) as z:
        raw=lambda suffix:z.read(next(k for k in z.namelist() if k.endswith(suffix)))
        meta=raw('/data.pkl'); data=raw('/data/0'); assert b'FloatStorage' in meta and b'BFloat16Storage' not in meta and raw('/byteorder')==b'little';return np.frombuffer(data,'<f4')


def main():
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);a=p.parse_args();b=a.base;c=a.candidate
    log=(c/'server.log').read_text(errors='replace');banks=re.findall(r'STRATA_STORE layer=(\d+) slots=(\d+) bytes=(\d+) backend=(\w+)',log)
    observed=re.findall(r'STRATA_FORWARD layer=0 call=(\d+) rows=(\d+) misses=(\d+) bytes=(\d+) backend=(\w+)',log)
    if len(banks)!=40 or {int(i[0]) for i in banks}!=set(range(40)) or not observed:raise ValueError('incomplete coverage')
    assert all(int(k)==128 and int(sz)==3164160*256 and backend=='acl_sync_mmap' for _,k,sz,backend in banks)
    req={}
    for key in ['response','forced-first-token','short-response']:
        base,test=(json.loads((d/(key+'.json')).read_text()) for d in [b,c]);req[key]={'equal_ids':base['output_ids']==test['output_ids'],'base_ids':base['output_ids'],'test_ids':test['output_ids'],'seconds':test['meta_info']['e2e_latency']}
    lf=sorted(c.glob('logits-*.pt')); assert len(lf)==len(list(b.glob('logits-*.pt')))==33; logits=[]
    for f in lf:
        y=tensor(f);ref=tensor(b/f.name);assert y.shape==ref.shape;ok=np.isfinite(y).all() and np.isfinite(ref).all();logits.append({'file':f.name,'max_abs':float(np.max(abs(y-ref))),'finite':bool(ok),'top1_equal':bool(np.argmax(y)==np.argmax(ref)),'allclose':bool(ok and np.allclose(y,ref,rtol=.01,atol=.01))})
    out=dict(layers=len(banks),routes=observed,requests=req,logits=logits)
    for key,d in [('base',b),('candidate',c)]:
        serverlog=(d/'server.log').read_text(errors='replace'); ready=(d/'npu-ready.txt').read_text();out[key]={'kv_tokens':re.findall(r'KV Cache is allocated.*?#tokens: (\d+)',serverlog),'mamba_slots':re.findall(r'Mamba Cache is allocated.*?max_mamba_cache_size: (\d+)',serverlog),'ready_board_mib':int(re.search(r'0000:01:00\.0.*?(\d+)\s*/\s*65536',ready).group(1))}
    out['cgroup_peak_bytes']=max(json.loads(l)['memory.peak'] for l in (c/'cgroup.jsonl').read_text().splitlines());print(json.dumps(out,indent=2)); assert all(r['equal_ids'] for r in req.values()) and all(r['allclose'] and r['top1_equal'] for r in logits)

if __name__=='__main__':main()
