"""收集 ARM 队列已完成的单元，并复用现有矩阵报表。"""
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from matrix_report import export

QUERY = '''
import hashlib, json, sys
from pathlib import Path
root = Path('/home/armuser/workspace/kv-mooncake-910b/arm-smoke')
state = root / sys.argv[1]
if not state.is_dir():
    raise FileNotFoundError(state)
inputs = {}
for marker in sorted(state.iterdir()):
    name = marker.read_text().strip()
    if not name:
        continue
    folder = (root / name).resolve()
    if folder.parent != root:
        raise ValueError(name)
    row = json.loads((folder/'summary.json').read_text())
    if row['id'] != marker.name or row['run'] != name:
        raise ValueError(name)
    k = row['tokens']//1024
    if k not in inputs:
        inputs[k] = hashlib.sha256((root.parent/'long-v2/data'/('%dk.jsonl'%k)).read_bytes()).hexdigest()
    history = [json.loads((folder/('group-%d'%i)/'history.json').read_text()) for i in range(row['groups'])]
    row['history_sha'] = hashlib.sha256(json.dumps(history,sort_keys=True).encode()).hexdigest()
    row['data_sha'] = inputs[k]
    row['ssd_buffer_mib'] = row['ssd_buffer_gib']*1024
    details = {key:json.loads((folder/key).read_text()) for key in ('groups.json','quality.json','before-stop.json') if (folder/key).exists()}
    print(json.dumps([row,details]))
'''


def collect(queue):
    if not re.fullmatch(r'matrix-[a-zA-Z0-9]{6}', queue):
        raise ValueError(queue)
    dest = ROOT/'evidence'/queue
    result = subprocess.check_output(['ssh','-o','BatchMode=yes','armuser@arm-lab.invalid',
                                      'sudo','-n','python3','-B','-',queue],
                                     input=QUERY, encoding='utf8', timeout=90)
    rows = []
    for line in result.splitlines():
        row, details = json.loads(line)
        folder = dest/row['run']
        if folder.resolve().parent != dest.resolve():
            raise ValueError(folder)
        folder.mkdir(parents=True,exist_ok=True)
        for key, value in {'result.json':row,**details}.items():
            (folder/key).write_text(json.dumps(value,ensure_ascii=False,indent=2), encoding='utf8')
        rows.append(row)
    if rows:
        export(rows,dest)
    print(f'{queue}: {len(rows)} 个已完成单元')


if __name__ == '__main__':
    collect(sys.argv[1])
