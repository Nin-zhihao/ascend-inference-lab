"""容器内执行一组或多组独立回访，保留逐请求和逐批计数。"""
import json
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from benchmark import call, cold_files, send, snap


def order(n, mixed):
    return [n-1-i//2 if i%2==0 else i//2 for i in range(n)] if mixed else list(range(n))


def collect(stop, out):
    with (out/'running.jsonl').open('x') as f:
        while not stop.wait(.5):
            try:
                metrics=call('/metrics',timeout=3).read().decode()
                entry={'time':time.monotonic()}
                for key in ['running','waiting']:
                    values=re.findall(r'^vllm:num_requests_'+key+r'(?:\{[^}]*\})? (\S+)',metrics,re.M)
                    if values:entry[key]=sum(map(float,values))
                print(json.dumps(entry),file=f,flush=True)
            except OSError as exc:print('采样失败',repr(exc),flush=True)


def retrieve(job):
    try:
        return send(job,matrix=True)
    except Exception as exc:
        return dict(id=job[0]['id'],phase=job[1],failure=repr(exc),correct=False)


def check_answer(row, keys):
    text=row['text']
    other=lambda s: sorted((set(re.findall(r'(?<!\d)\d{6}(?!\d)',s))&keys)-{row['key']})
    row['other_codes']=other(text)
    if row['phase'] not in ('first','cold') or (row['correct'] and not row['other_codes']):return
    stop=next((i for i,t in enumerate(row['ids']) if t in (248046,248044)),None)
    if stop is None:return
    from tokenizers import Tokenizer
    answer=Tokenizer.from_file('/model/tokenizer.json').decode(row['ids'][:stop])
    row['natural_end']=stop
    row['forced_tail_warning']=True
    row['correct']=bool(answer.strip()) and row['key'] not in answer
    row['other_codes']=other(answer)


def batch(pool, path, phase, jobs, start, keys):
    snap(path/f'{phase}-{start}.txt')
    rows=list(pool.map(retrieve,jobs))
    with (path/'requests.jsonl').open('a') as f:
        for row in rows:
            if not row.get('failure'):
                check_answer(row,keys)
            print(json.dumps(row,ensure_ascii=False),file=f)
    print(path.name,phase,start,[round(r.get('ttft',-1),3) for r in rows],
          [r['id'] for r in rows if not r['correct'] or r.get('other_codes')],flush=True)
    if any(r.get('failure') for r in rows):raise RuntimeError('请求失败，见逐条记录')
    return rows


def run_group(out, c, data, group, pool):
    path=out/f'group-{group}'
    path.mkdir()
    n=c['sessions']
    offset=c['offset']+group*n
    items=data[offset:offset+n]
    assert len(items)==n
    keys={x['key'] for x in items}
    ref=c.get('reference')
    history={} if not ref else json.loads((Path('/exp/evidence')/ref/path.name/'history.json').read_text())
    if c['scenario']!='S1':
        actual={}
        for j in range(0,n,c['first']):
            jobs=[(x,'first',x['prefix'],128) for x in items[j:j+c['first']]]
            for row in batch(pool,path,'first',jobs,j,keys):
                actual[str(row['id'])]=row['ids']
        snap(path/'first-end.txt')
        start=time.monotonic()
        if not ref:
            assert c['arm']=='GM'
            history=actual
        assert actual.keys()==history.keys() and all(len(x)==128 for x in history.values())
        (path/'history.json').write_text(json.dumps(history))
        common={k:next((i for i,(x,y) in enumerate(zip(v,history[k])) if x!=y),128) for k,v in actual.items()}
        (path/'common.json').write_text(json.dumps(common))
        if c['scenario']=='S3':
            if c['arm']=='GMS':
                time.sleep(max(0,start+min(9,c['gap']/2)-time.monotonic()))
                cold_files(path/'cold.json',required=False)
            delay=start+c['gap']-time.monotonic()
            if delay<0:raise RuntimeError('文件操作超过等待窗口，须配对重测')
            time.sleep(delay)
    indices=order(n,c['order']=='mixed')
    for j in range(0,n,c['follow']):
        jobs=[]
        for idx in indices[j:j+c['follow']]:
            x=items[idx]
            if c['scenario']=='S1':
                # 用独立材料扩展首次输入，不插入模型历史。
                prompt=x['prefix'][:180]+data[-1]['prefix'][idx*256:idx*256+256]+x['prefix'][180:]
                phase='cold'
            else:
                prompt=x['prefix']+history[str(x['id'])]+x['question']
                phase='follow'
            assert len(prompt)==c['tokens']
            jobs.append((x,phase,prompt,c['output']))
        batch(pool,path,phase,jobs,j,keys)
    snap(path/f'{phase}-end.txt')
    return items


def main():
    out=Path('/out')
    c=json.loads((out/'cell.json').read_text())
    data=list(map(json.loads,Path(f"/exp/data/{c['tokens']//1024}k.jsonl").read_text().splitlines()))
    probe=data[-1]
    with ThreadPoolExecutor(c['server']) as pool:
        for width in sorted({1,4,c['server']}):
            jobs=[(probe,'first',probe['prefix'][i:i+512],48) for i in range(width)]
            if any(r.get('failure') for r in pool.map(retrieve,jobs)):raise RuntimeError('预热请求失败')
        stop=threading.Event()
        monitor=threading.Thread(target=collect,args=(stop,out),daemon=True)
        monitor.start()
        try:
            for group in range(c['groups']):run_group(out,c,data,group,pool)
        finally:
            stop.set()
            monitor.join(5)
    if c.get('check'):
        from matrix_check import check
        check(out,c,data)


if __name__=='__main__':main()
