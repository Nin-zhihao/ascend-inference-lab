"""Verify historical workload files, independent of any previous engine's results."""
import argparse,hashlib,json
from pathlib import Path
SHA='9c29c6eaf19e2bb92b9f248f5a9e1b1d8a07671c12174b75691d3d9f521dd2c5'
def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('out',type=Path);a=p.parse_args();raw=(a.inputs/'manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==SHA;spec=json.loads(raw); lengths=[1024,2048,4096,8192,16384,32768];cs=[1,2,4,8,16];assert spec['rounds']==3 and spec['order']==['AB','BA','AB'];cells=spec['cells'];assert len(cells)==30 and {(r['input_tokens'],r['concurrency']) for r in cells}=={(l,c) for l in lengths for c in cs}
    for r in cells:
        l,c=r['input_tokens'],r['concurrency'];primary=l in (8192,16384) and c in (8,16);assert r['primary']==primary and r['output_tokens']==1024 and r['requests']==(max(200,20*c) if primary else max(30,5*c))
    files={};domains=['mixed-domain','same-domain']
    for domain in domains:
        for l in lengths:
            name=f'{domain}-{l}.json';payload=(a.inputs/name).read_bytes();sha=hashlib.sha256(payload).hexdigest();ref=spec['files'][name];assert sha==ref['sha256'] and ref['length']==l and ref['count']==320
            ids=json.loads(payload);assert len(ids)==len({tuple(r) for r in ids})==320 and all(len(r)==l and all(type(v) is int and 0<=v<248320 for v in r) for r in ids); files[name]=dict(sha256=sha,unique_inputs=len(ids),tokens_per_input=l)
    a.out.write_text(json.dumps(dict(manifest=SHA,domains=domains,verified_files=files,cells=cells,process_order=spec['order'],requests_per_arm_per_round_per_domain=sum(r['requests'] for r in cells),total_output_tokens_per_arm_per_domain=sum(r['requests'] for r in cells)*1024*3,scope='Inputs and sample counts only. No engine run or gate result.'),indent=2))
if __name__=='__main__':main()
