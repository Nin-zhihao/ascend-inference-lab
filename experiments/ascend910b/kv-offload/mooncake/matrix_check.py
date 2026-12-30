"""发布复测后的独立抽查，不将精度探针计入性能采样。"""
import json
import time
from benchmark import call, snap
from analyze import delta
from verify_accuracy import score


def check(out,c,data):
    records=[]
    history=json.loads((out/'group-0/history.json').read_text())
    for x in data[c['offset']:c['offset']+3]:
        idx=x['id']
        prompt=x['prefix']+history[str(idx)]+x['question']
        salt=f"matrix-{c['id']}-{idx}"
        def request(ids, namespace, count):
            return json.load(call('/v1/completions',dict(model='/model',prompt=ids,temperature=0,
                max_tokens=count,cache_salt=namespace,return_token_ids=True),timeout=1800))['choices'][0]
        # 用独立命名空间构建外部历史，重置仅作用于当前隔离进程的本地前缀。
        request(x['prefix'],salt,16)
        for _ in range(30):
            time.sleep(.5)
            if json.load(call('/reset_prefix_cache?reset_external=false',{}))['success']:break
        else:raise RuntimeError('无法为精度探针隔离历史')
        def probe(kind, fn):
            before=out/f'probe-{idx}-{kind}.before';after=out/f'probe-{idx}-{kind}.after'
            snap(before);values=fn();snap(after)
            return values,delta(before,after)
        ref=next(json.loads(line)['ids'] for line in (out/'group-0/requests.jsonl').read_text().splitlines()
                 if json.loads(line)['phase']=='follow' and json.loads(line)['id']==idx)
        ext,es=probe('external',lambda:score(prompt,ref,salt))
        cold,cs=probe('cold',lambda:score(prompt,ref,salt+'-cold'))
        normal=request(prompt,salt,1024)
        record=dict(id=idx,external=es,cold=cs,top1=sum(a['token']==b['token'] for a,b in zip(ext,cold)),
                    top10=sum(len(a['top'].keys()&b['top'].keys())/10 for a,b in zip(ext,cold))/32,
                    natural=normal['text'],finish=normal.get('finish_reason'),correct=normal['text'].strip().startswith(x['key']),
                    external_scores=ext,cold_scores=cold)
        records.append(record)
        (out/'quality.json').write_text(json.dumps(records,ensure_ascii=False))
        print('质量抽查',idx,es,cs,record['top1'],record['correct'],flush=True)
