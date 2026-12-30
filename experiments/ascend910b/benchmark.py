"""无重试的固定 token 闭环基准；原始逐请求数据是汇总的唯一来源。"""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import pathlib
import statistics
import time
import urllib.error
import urllib.request


def percentile(values, q):
    data = sorted(values)
    if not data:
        return None
    index = (len(data) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    return data[lower] + (data[upper] - data[lower]) * (index - lower)


def summarize(rows, expected_input, expected_output):
    if not rows:
        raise ValueError('empty results')
    valid = []
    for row in rows:
        usage = row.get('usage', {})
        ok = (row.get('http_status') == 200 and row.get('sse_done') is True
              and row.get('error') is None and row.get('first_content') is not None
              and row.get('last_content') is not None
              and usage.get('prompt_tokens') == expected_input
              and usage.get('completion_tokens') == expected_output)
        if ok:
            valid.append(row)
    wall = max(r['ended'] for r in rows) - min(r['started'] for r in rows)
    if wall <= 0:
        raise ValueError('nonpositive wall duration')
    metrics = {'ttft_s': [], 'e2e_s': [], 'tpot_ms': []}
    for row in valid:
        metrics['ttft_s'].append(row['first_content'] - row['started'])
        metrics['e2e_s'].append(row['ended'] - row['started'])
        if expected_output > 1:
            metrics['tpot_ms'].append(1000 * (row['last_content'] - row['first_content']) / (expected_output - 1))
    return {'attempted': len(rows), 'valid': len(valid), 'failed': len(rows)-len(valid),
            'wall_s': wall, 'output_tokens_s': len(valid)*expected_output/wall,
            'passed': len(valid)==len(rows),
            'metrics': {k: {'mean': statistics.mean(v) if v else None,
                            'p50': percentile(v,.5), 'p95': percentile(v,.95), 'p99': percentile(v,.99)}
                        for k,v in metrics.items()}}


def read_sse(lines, row, clock=time.monotonic):
    """时间仅记录非空内容，usage块和DONE不充当首末token。"""
    row.update(first_content=None, last_content=None, usage={}, sse_done=False, events=[])
    for line in lines:
        text = line.decode('utf-8').strip()
        if not text.startswith('data:'):
            continue
        data = text[5:].strip()
        received = clock()
        if data == '[DONE]':
            row['sse_done'] = True
            break
        event = json.loads(data)
        row['events'].append({'at': received, 'data': event})
        if event.get('error'):
            raise RuntimeError(str(event['error']))
        if event.get('usage'):
            row['usage'] = event['usage']
        has_content = any(bool(c.get('text') or c.get('delta', {}).get('content')) for c in event.get('choices', []))
        if has_content:
            if row['first_content'] is None:
                row['first_content'] = received
            row['last_content'] = received


def request_once(url, model, token_ids, output_tokens, sequence):
    body={'model':model,'prompt':token_ids,'temperature':0,'seed':42,'max_tokens':output_tokens,
          'ignore_eos':True,'stream':True,'stream_options':{'include_usage':True}}
    row={'sequence':sequence,'started':time.monotonic(),'error':None,'http_status':None}
    try:
        req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=600) as response:
            row['http_status']=response.status
            read_sse(response,row)
    except Exception as exc:
        row['error']=repr(exc)
    finally:
        row['ended']=time.monotonic()
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=pathlib.Path,required=True)
    parser.add_argument('--output',type=pathlib.Path,required=True)
    parser.add_argument('--url',default='http://127.0.0.1:18081/v1/completions')
    parser.add_argument('--model',default='strata-baseline-35b')
    parser.add_argument('--concurrency',type=int,required=True)
    parser.add_argument('--requests',type=int,required=True)
    parser.add_argument('--output-tokens',type=int,default=1024)
    parser.add_argument('--freeze',type=pathlib.Path,required=True,help='Frozen engine/protocol/input manifest')
    args=parser.parse_args()
    if args.concurrency<1 or args.requests<args.concurrency or args.output_tokens<2:
        parser.error('requests >= concurrency >= 1 required')
    payload=args.inputs.read_bytes()
    frozen=json.loads(args.freeze.read_bytes())
    if hashlib.sha256(payload).hexdigest()!=frozen['input_sha256']:
        parser.error('input bytes differ from frozen manifest')
    inputs=json.loads(payload)
    if len(inputs)<args.requests or len({len(p) for p in inputs[:args.requests]})!=1:
        parser.error('one fixed input length and at least N frozen prompts required')
    if args.output.exists():
        parser.error('output already exists; preserve previous evidence')
    args.output.mkdir(parents=True)
    (args.output/'benchmark.source.py').write_bytes(pathlib.Path(__file__).read_bytes())
    (args.output/'inputs.json').write_bytes(payload)
    (args.output/'freeze.json').write_bytes(args.freeze.read_bytes())
    (args.output/'manifest.json').write_text(json.dumps({'arguments':vars(args),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'clock':'time.monotonic, seconds on client host','input_sha256':hashlib.sha256(payload).hexdigest(),'freeze_sha256':hashlib.sha256(args.freeze.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'retries':0,'frozen':frozen},default=str,indent=2))
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures=[executor.submit(request_once,args.url,args.model,inputs[i],args.output_tokens,i) for i in range(args.requests)]
        with (args.output/'requests.jsonl').open('w',encoding='utf-8') as raw:
            for future in concurrent.futures.as_completed(futures):
                row=future.result(); rows.append(row)
                raw.write(json.dumps(row,ensure_ascii=False)+'\n'); raw.flush()
    summary=summarize(rows,len(inputs[0]),args.output_tokens)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
    return 0 if summary['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
