"""从逐请求JSON独立复算，不导入基准的汇总代码。"""
import argparse
import hashlib
import json
import math
import pathlib

parser=argparse.ArgumentParser()
parser.add_argument('directory',type=pathlib.Path)
parser.add_argument('--inputs',type=pathlib.Path,required=True)
args=parser.parse_args()
manifest=json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
rows=[json.loads(line) for line in (args.directory/'requests.jsonl').read_text(encoding='utf-8').splitlines()]
summary=json.loads((args.directory/'summary.json').read_text(encoding='utf-8'))
input_bytes=args.inputs.read_bytes()
assert hashlib.sha256(input_bytes).hexdigest()==manifest['input_sha256']==manifest['frozen']['input_sha256']
inputs=json.loads(input_bytes)
expected_output=manifest['arguments']['output_tokens']
expected_input=manifest['frozen']['input_tokens']
successful=[]
for row in rows:
    usage=row.get('usage') or {}
    if row.get('http_status')==200 and row.get('sse_done') and row.get('error') is None and row.get('first_content') is not None and row.get('last_content') is not None and usage.get('prompt_tokens')==expected_input and usage.get('completion_tokens')==expected_output:
        assert row['started']<=row['first_content']<=row['last_content']<=row['ended']
        successful.append(row)
assert len(rows)==summary['attempted']==manifest['arguments']['requests']
assert len(successful)==summary['valid']
assert len(rows)-len(successful)==summary['failed']
assert len(set(row['sequence'] for row in rows))==len(rows)
assert all(len(inputs[row['sequence']])==expected_input for row in rows)
wall=max(row['ended'] for row in rows)-min(row['started'] for row in rows)
throughput=sum(row['usage']['completion_tokens'] for row in successful)/wall
assert abs(wall-summary['wall_s'])<1e-9
assert abs(throughput-summary['output_tokens_s'])<1e-9
for key,values in {
    'ttft_s':[row['first_content']-row['started'] for row in successful],
    'e2e_s':[row['ended']-row['started'] for row in successful],
    'tpot_ms':[1000*(row['last_content']-row['first_content'])/(row['usage']['completion_tokens']-1) for row in successful],
}.items():
    values.sort()
    if not values:
        continue
    for q,label in [(.5,'p50'),(.95,'p95'),(.99,'p99')]:
        pos=q*(len(values)-1)
        result=values[math.floor(pos)]*(1-(pos%1))+values[math.ceil(pos)]*(pos%1)
        assert abs(result-summary['metrics'][key][label])<1e-9,(key,label)
report={'passed':True,'source':'requests.jsonl','rows':len(rows),'valid':len(successful),'wall_s':wall,'output_tokens_s':throughput,'audit_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'input_sha256_verified':manifest['input_sha256']}
(args.directory/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
