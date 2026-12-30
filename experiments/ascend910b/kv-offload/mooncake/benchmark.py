"""固定 token 输入，独立记录首问、续问及服务端计数。"""
import os, time, json, sys, re, urllib.request as http, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
URL='http://127.0.0.1:18082'

def call(endpoint,body=None,timeout=600):
    try:
        return http.urlopen(http.Request(URL+endpoint,None if body is None else json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read()[:500]) from e

def snap(path):
    text=call('/metrics').read().decode()
    path.write_text('\n'.join(x for x in text.splitlines() if x.startswith('vllm:') and '_bucket' not in x and any(k in x for k in ['spec_decode','cache','prefill','external','preemption','prompt_tokens','queue_time','num_requests','kv_transfer','recomputed'])))

def send(job, *, matrix=False):
    item,phase,prompt,n=job
    body=dict(model='/model',prompt=prompt,max_tokens=n,temperature=0,seed=42,ignore_eos=True,stream=True,return_token_ids=True,stream_options=dict(include_usage=True))
    r=dict(id=item['id'],phase=phase,goal=n,start=time.monotonic(),ids=[],text='',key=item['key'])
    done=False
    with call('/v1/completions',body,1800 if matrix else 600) as resp:
        for line in resp:
            if not line.startswith(b'data: '):continue
            if b'[DONE]' in line:
                done=True
                break
            d=json.loads(line[6:]);assert 'error' not in d,d
            if d.get('usage'):r['usage']=d['usage']
            if matrix:r.setdefault('request_id',d.get('id'))
            for c in d.get('choices',[]):
                if c.get('token_ids'):
                    now=time.monotonic();r.setdefault('first',now);r['last']=now;r['ids'].extend(c['token_ids'])
                r['text']+=c.get('text','')
    if matrix and not done:raise ValueError('流未完整结束')
    assert len(r['ids'])==n and r['usage']['prompt_tokens']==len(prompt), (len(r['ids']),r.get('usage'))
    r.update(ttft=r['first']-r['start'],tpot=(r['last']-r['first'])/(n-1),e2e=r['last']-r['start'])
    numbers=re.findall(r'(?<!\d)\d{6}(?!\d)',r['text'][:100])
    r['correct']=r['key'] not in r['text'] if phase in ('first','cold') else numbers[:1]==[r['key']]
    return r

def cold_files(output,required=True):
    # 仅对本轮绑定到 /kv 的普通数据文件发出逐文件建议，不操作全局页缓存。
    records=[]
    for path in Path('/kv/rank_0').glob('*.bucket'):
        with path.open('rb') as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            records.append([path.name,os.fstat(f.fileno()).st_size])
    output.write_text(json.dumps(records))
    if required and not records:raise RuntimeError('尚无已落盘的会话')

def run(out,ref,goal):
    data=json.loads(Path('/exp/sessions.json').read_text());dest=out/str(goal);dest.mkdir()
    history={} if ref.samefile(out) and goal==128 else {r['id']:r['ids'] for r in map(json.loads,(ref/'128/requests.jsonl').read_text().splitlines()) if r['phase']=='first'}
    with ThreadPoolExecutor(4) as pool,(dest/'requests.jsonl').open('x') as f:
        def batch(jobs):
            rows=list(pool.map(send,jobs))
            for r in rows:print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
            print(rows[0]['phase'],rows[0]['id'],[round(r['ttft'],3) for r in rows],[r['correct'] for r in rows],flush=True)
            return rows
        assert goal in (128,1024)
        warm=data[12];a=send((warm,'first',warm['prefix'],128));b=send((warm,'follow',warm['prefix']+a['ids']+warm['question'],64))
        (dest/'immediate.json').write_text(json.dumps([a,b]));print('immediate',a['ttft'],b['ttft'],b['text'][:60],flush=True);assert b['correct']
        if os.getenv('WARM_C4')=='1':
            # 单路检索预热不能覆盖首次多路编译。独立短提示不占用完整历史块。
            prompts=[warm['prefix'][i*512:(i+1)*512] for i in range(4)]
            probes=list(pool.map(send,[(warm,'first',prompt,32) for prompt in prompts]))
            (dest/'warm4.json').write_text(json.dumps(probes))
        for phase in ['first','follow']:
            for start in (0,4,8):
                snap(dest/f'{phase}-{start}.txt')
                jobs=[]
                for item in data[start:start+4]:
                    prompt=item['prefix']+(history[item['id']]+item['question'] if phase=='follow' else [])
                    jobs.append((item,phase,prompt,128 if phase=='first' else goal))
                rows=batch(jobs)
                if phase=='first':
                    for r in rows:history.setdefault(r['id'],r['ids'])
            snap(dest/f'{phase}-end.txt')
            if phase=='first':
                until=time.monotonic()+12
                if os.getenv('COLD_FILES')=='1':
                    time.sleep(9)
                    cold_files(dest/'cold.json')
                time.sleep(max(0,until-time.monotonic()))
if __name__=='__main__':run(Path('/out'),Path('/exp/evidence')/sys.argv[1],int(sys.argv[2]))

