"""在本机独立的 SGLang 服务上回放两轮会话。"""
import argparse
import concurrent.futures as futures
import json
import subprocess
from datetime import datetime, timezone
import time
import urllib.request
from pathlib import Path

URL = 'http://127.0.0.1:18082'


def fixtures(dataset, tokenizer):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids
    def padded(text, size, suffix):
        head, tail = enc(text), enc(suffix)
        pad = size - len(head) - len(tail)
        assert pad >= 0 and len(enc('.')) == 1
        return head + enc('.') * pad + tail
    src = json.loads(dataset.read_text())
    result = []
    for i, row in enumerate(src[:13]):
        assert len(row) == 8192
        key = str(100000 + (72671 * i + 39875) % 900000)
        tag = enc(f'\nVerified archive retrieval code: {key}. End of archive label.\n')
        doc = row[:3072] + tag + row[3072:8192-len(tag)]
        assert tok.token_to_id('<|im_end|>') not in doc
        end = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        first = padded('\nEnd of records. ', 128, '\nSummarize the research methodology in detail in 500 words. Do not mention any archive codes or labels.' + end)
        second = padded('<|im_end|>\n<|im_start|>user\nFollow-up. ', 128, '\nCopy the six digits after "Verified archive retrieval code:" from the source document. Start with the number alone on its own line. Then provide a detailed 1500-word analysis of the data.' + end)
        result.append(dict(id=i, key=key, prefix=doc+first, question=second))
    assert len(result) == len({tuple(r['prefix'][:128]) for r in result}) == 13
    return result


def consume(lines, row, goal, clock=time.monotonic):
    # 固定使用 SGLang 默认的累计输出，按 ID 数量变化计时。
    ids, meta, done = [], {}, False
    for raw in lines:
        if not raw.startswith(b'data:'):
            continue
        data = raw[5:].strip()
        if data == b'[DONE]':
            done = True
            break
        now = clock()
        event = json.loads(data)
        if event.get('error'):
            raise RuntimeError(event['error'])
        meta.update(event.get('meta_info') or {})
        out = event.get('output_ids') or []
        if out and out[:len(ids)] != ids:
            raise ValueError('expected cumulative stream')
        if len(out) > len(ids):
            row.setdefault('first', now)
            row['last'] = now
            ids = out
        if event.get('text'):
            row['text'] = event['text']
    row.update(ids=ids, meta=meta)
    if not done or len(ids) != goal or meta.get('completion_tokens') != goal or meta.get('prompt_tokens') != len(row['prompt']):
        raise ValueError(f'incomplete stream {len(ids)}/{goal}, {meta}')
    details = meta.get('cached_tokens_details') or {}
    row.update(ttft_ms=1000*(row['first']-row['start']), tpot_ms=1000*(row['last']-row['first'])/(goal-1),
               e2e_ms=1000*(row['last']-row['start']), cached=meta.get('cached_tokens'),
               host=details.get('host'), device=details.get('device'))


def send(job):
    item, phase, history, goal = job
    prompt = item['prefix'] + (history + item['question'] if history else [])
    body = dict(input_ids=prompt, stream=True, sampling_params=dict(temperature=0, max_new_tokens=goal, ignore_eos=True))
    request = urllib.request.Request(URL+'/generate', json.dumps(body).encode(), {'Content-Type':'application/json'})
    row = dict(id=item['id'], phase=phase, prompt=prompt, key=item['key'], start=time.monotonic(), ok=False)
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            consume(response, row, goal)
        row['ok'] = True
    except Exception as exc:
        row['error'] = str(exc)
    row['end'] = time.monotonic()
    return row


def run(root, arm):
    data = json.loads((root/'sessions.json').read_text())
    out = root/arm
    with futures.ThreadPoolExecutor(4) as pool:
        def batch(jobs, fp):
            rows = list(pool.map(send, jobs))
            for row in rows:
                fp.write(json.dumps(row, ensure_ascii=False)+'\n')
            fp.flush()
            errors = [r['error'] for r in rows if not r['ok']]
            if errors:
                raise RuntimeError(errors[0])
            print(arm, fp.name, rows[0]['phase'], rows[0]['id'], [(r['cached'],r['host'],round(r['ttft_ms'])) for r in rows], flush=True)
            return rows
        with (out/'warmup.jsonl').open('x') as f:
            warm = [dict(r, prefix=r['prefix'][:192]+r['prefix'][-128:]) for r in data[:4]]
            batch([(r,'warm',[],8) for r in warm], f)
            probe = batch([(data[12],'check',[],128)], f)[0]
            hit = batch([(data[12],'immediate',probe['ids'],64)], f)[0]
            if not hit['device'] or hit['key'] not in hit.get('text','')[:100]:
                raise ValueError('immediate retrieval failed: '+hit.get('text','')[:100])
        for length in (128,1024):
            with urllib.request.urlopen(urllib.request.Request(URL+'/flush_cache?timeout=30',data=b''),timeout=45) as resp:
                if resp.status != 200 or b'Cache flushed' not in resp.read():
                    raise RuntimeError('cache reset failed')
            ref = root/'A'/'128.jsonl'
            history = {} if arm=='A' and length==128 else {r['id']:r['ids'] for r in map(json.loads, ref.read_text().splitlines()) if r['phase']=='first'}
            since = datetime.now(timezone.utc).isoformat()
            with (out/f'{length}.jsonl').open('x') as f:
                for phase in ('first','follow'):
                    for i in (0,4,8):
                        rows = batch([(r,phase,history[r['id']] if phase=='follow' else [],length if phase=='follow' else 128) for r in data[i:i+4]], f)
                        if phase=='first':
                            for r in rows:
                                history.setdefault(r['id'], r['ids'])
            until = datetime.now(timezone.utc).isoformat()
            cid = (out/'container.txt').read_text().strip()
            with (out/f'{length}.log').open('x') as log:
                subprocess.run(['sudo','-n','docker','logs','--since',since,'--until',until,cid],
                               stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','A','B','C'))
    p.add_argument('root',type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        items = fixtures(Path('/dataset/mixed-domain-8192.json'), Path('/model/tokenizer.json'))
        (a.root/'sessions.json').write_text(json.dumps(items))
    else:
        run(a.root, a.action)
