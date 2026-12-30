"""One fixed G2 request population and temporally aligned board/allocator samples."""
import argparse,concurrent.futures,hashlib,json,re,subprocess,threading,time,urllib.request
from pathlib import Path

def mib(s):
    return int(re.search(r'0000:01:00\.0.*?(\d+)\s*/\s*65536',s).group(1))
def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('input',type=Path);a=p.parse_args();out=a.out;cid=(out/'container.txt').read_text().strip();info=json.loads(subprocess.check_output(['sudo','-n','docker','inspect',cid]))[0];assert info['State']['Running'];data=a.input.read_bytes();assert hashlib.sha256(data).hexdigest()=='4098ff12b00fffba7ffb0a7d8dce7afa8bb0ec7695e637ab0f7f5d18c94d95ed';prompts=json.loads(data)[:8];assert len(prompts)==8 and all(len(r)==1024 for r in prompts)
    board_stop=threading.Event();errors=[];samples=[]
    def monitor():
        try:
            with (out/'board-window.jsonl').open('x') as f:
                while not board_stop.is_set():
                    start=time.time();s=subprocess.check_output(['npu-smi','info'],timeout=10).decode();end=time.time();point=dict(epoch=(start+end)/2,begin=start,end=end,board_mib=mib(s));samples.append(point);f.write(json.dumps(point)+'\n');f.flush();board_stop.wait(.25)
        except Exception as exc:errors.append(str(exc))
    def ordered_batch():
        keys=[f'g2-fixed-{i:02}' for i in range(len(prompts))]
        body=dict(rid=keys,input_ids=prompts,sampling_params=dict(temperature=0,max_new_tokens=64,ignore_eos=True))
        req=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(body).encode(),{'Content-Type':'application/json'})
        resp=json.load(urllib.request.urlopen(req,timeout=1800));assert len(resp)==8
        values={r['meta_info']['id']:r for r in resp};assert set(values)==set(keys)
        assert all(r['meta_info']['prompt_tokens']==1024 and r['meta_info']['completion_tokens']==len(r['output_ids'])==64 for r in resp)
        return [values[k]['output_ids'] for k in keys]
    t=threading.Thread(target=monitor);t.start();marker=out/'memory-window';marker.touch(exist_ok=False);start=time.time();success=False
    try:
        outputs=ordered_batch()
        success=True
    finally:
        end=time.time();marker.unlink();board_stop.set();t.join()
    assert not errors and len(samples)>=3; (out/'g2-output-ids.json').write_text(json.dumps(outputs));identity=next(m for m in info['Mounts'] if m['Destination']=='/model'); assert not identity['RW'];result=dict(start=start,end=end,success=success,model='Qwen3.6-35B-A3B ModelSlim W8',container_id=cid,image_id=info['Image'],input_digest=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),output_digest=hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),workload='C8 / 1024 input / 64 committed / greedy, cold-start, ordered atomic batch',mode='graph-only',checkpoint=identity['Source'],hbm_limit=65536,idle_board_mib=mib((out/'npu-before.txt').read_text()));(out/'g2-window.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
