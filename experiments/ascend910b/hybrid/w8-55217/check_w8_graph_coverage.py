"""Exercise every actual unpadded decode bucket on a dedicated graph-only service."""
import collections,datetime,hashlib,json,re,shlex,subprocess,sys,urllib.request
from pathlib import Path

def main(root,reference):
    cfg=json.loads(subprocess.check_output(['sudo','-n','docker','inspect',(root/'container.txt').read_text().strip()]))[0];assert cfg['State']['Running'] and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and cfg['Name']=='/strata-hybrid-'+root.name;cmd=shlex.split(cfg['Config']['Cmd'][1].partition('; exec ')[2]);idx=cmd.index('--cuda-graph-bs-decode');assert cmd[idx+1:idx+17]==list(map(str,range(1,17))) and '--disable-cuda-graph-padding' in cmd and '--disable-cuda-graph' not in cmd and not any(s.startswith('--speculative') for s in cmd)
    raw=(reference/'batch-references.json').read_bytes();refs=json.loads(raw);o=root/'graph-coverage';o.mkdir(exist_ok=False);cases=[];begin=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat();rid=cfg['Id'];run_rows=0
    for n in range(1,17):
        prompts=refs['prompts'][:n];assert len(prompts)==n;obj={'text':prompts,'sampling_params':{'temperature':0,'max_new_tokens':12}};req=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(obj).encode(),{'Content-Type':'application/json'});start=begin()
        with urllib.request.urlopen(req,timeout=900) as result:resp=json.load(result)
        end=begin();dump=subprocess.check_output(['sudo','-n','docker','logs','--since',start,'--until',end,rid],stderr=subprocess.STDOUT).decode(errors='replace');(o/f'c{n}.log').write_text(dump);(o/f'c{n}.json').write_text(json.dumps(resp));steps=re.findall(r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False)',dump);assert isinstance(resp,list) and len(resp)==n and all(r['output_ids']==refs['responses'][i]['output_ids'] and r['meta_info']['finish_reason']['type']=='stop' for i,r in enumerate(resp));assert (str(n),'True') in steps and all(graph=='True' for _,graph in steps),(n,steps);buckets=collections.Counter(int(actual) for actual,_ in steps);run_rows+=n;cases.append(dict(requested=n,replayed=dict(buckets),graph_steps=len(steps),eager_fallbacks=0,exact=n,start=start,end=end))
    assert run_rows==136;(o/'coverage.json').write_text(json.dumps(dict(image=cfg['Image'],container=rid,reference_sha=hashlib.sha256(raw).hexdigest(),cases=cases,exact=run_rows,scope='Full-model graph-only TP1. C1..16 independent serial client batches with B0 greedy outputs. No MTP or formal throughput.'),indent=2))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
