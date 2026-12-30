"""仅比较相同 token 前缀上的 Top10 对数概率。发生分歧后用参考前缀重新请求。"""
from benchmark import call, snap
import json, math, sys, time, os
from pathlib import Path

def score(prompt,answer,salt=None):
    result=[]
    while len(result)<32:
        n=len(result)
        req=dict(model='/model',prompt=prompt+answer[:n],temperature=0,max_tokens=32-n,ignore_eos=True,logprobs=10,return_token_ids=True,return_tokens_as_token_ids=True)
        if salt:req['cache_salt']=salt
        choice=json.load(call('/v1/completions',req))['choices'][0]
        for tok,probs in zip(choice['token_ids'],choice['logprobs']['top_logprobs']):
            assert len(probs)>=10 and all(math.isfinite(v) for v in probs.values())
            ref=answer[len(result)]
            result.append(dict(token=tok,ref=ref,score=probs.get('token_id:'+str(ref)),top=probs))
            if tok!=ref:break
        assert len(result)>n
    return result

def verify():
    ref=Path('/exp/evidence')/sys.argv[1];out=Path('/out');data=json.loads(Path('/exp/sessions.json').read_text())
    rows=list(map(json.loads,(ref/'128/requests.jsonl').read_text().splitlines()))
    def evict():
        for i in range(6,12):json.load(call('/v1/completions',dict(model='/model',prompt=data[i]['prefix'],max_tokens=1,temperature=0)))
    for cycle in range(2 if out.samefile(ref) else 1):
        if sys.argv[2:]!=['fresh']:evict()
        for i in (0,1,2):
            prompt=data[i]['prefix']+rows[i]['ids']+data[i]['question']
            if os.getenv('VLLM_SERVER_DEV_MODE')=='1':
                # 只在隔离容器内的精度检查阶段清理本地前缀，保留外部副本。
                if sys.argv[2:]==['fresh']:
                    snap(out/f'prime-{i}.before')
                json.load(call('/v1/completions',dict(model='/model',prompt=data[i]['prefix'],max_tokens=16,temperature=0)))
                for attempt in range(20):
                    time.sleep(.5)
                    if json.load(call('/reset_prefix_cache?reset_external=false',{}))['success']:break
                else:raise RuntimeError('本地前缀仍被占用')
            for kind in ['restore','local']:
                path=out/f'check-{cycle}-{i}-{kind}'
                snap(path.with_suffix('.before'));s=score(prompt,rows[i+12]['ids']);snap(path.with_suffix('.after'))
                path.with_suffix('.json').write_text(json.dumps(s));print(path,sum(x['token']==x['ref'] for x in s),flush=True)
def matched():
    # 同一进程用不同缓存命名空间生成相同匹配长度的显存命中和全量重算。
    ref=Path('/exp/evidence')/sys.argv[1];out=Path('/out');data=json.loads(Path('/exp/sessions.json').read_text())
    rows=list(map(json.loads,(ref/'128/requests.jsonl').read_text().splitlines()))
    for i,hit in enumerate([6912,8064,5760]):
        prompt=data[i]['prefix']+rows[i]['ids']+data[i]['question']
        for kind in ('external','cold','local'):
            salt=None if kind=='external' else f'comparison-{kind}-{i}'
            if kind=='local':
                json.load(call('/v1/completions',dict(model='/model',prompt=prompt[:hit+1],max_tokens=1,temperature=0,cache_salt=salt)))
            path=out/f'matched-{i}-{kind}'
            snap(path.with_suffix('.before'));s=score(prompt,rows[i+12]['ids'],salt);snap(path.with_suffix('.after'))
            path.with_suffix('.json').write_text(json.dumps(s));print(path,flush=True)

if __name__=='__main__':
    if sys.argv[2:]==['matched']:matched()
    else:verify()
