import hashlib
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CFG = json.loads((BASE / 'configs/baseline.json').read_text())
DOCKER = ['docker', 'exec', CFG['container']]
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def cmd(*args, timeout=8):
    return subprocess.check_output(args, text=True, timeout=timeout).strip()


def get(path):
    with HTTP.open(CFG['url'] + path, timeout=4) as response:
        if response.geturl() != CFG['url'] + path:
            raise RuntimeError('Unexpected redirect')
        return response.read().decode()


def cards(text):
    result = {}
    for line in text.splitlines():
        parts = [x.strip() for x in line.split('|')]
        if len(parts) < 5:
            continue
        if parts[2] == 'Ascend950PR':
            key = parts[1]
            if parts[3] != 'OK':
                raise RuntimeError('NPU health ' + line)
            power, temp = parts[4].split()[:2]
            result[key] = dict(watts=float(power), temp=float(temp))
        elif ':' in parts[3] and not parts[1] and not parts[2]:
            numbers = re.findall(r'\d+(?:\.\d+)?', parts[4])
            result[key].update(util=float(numbers[0]), hbm=int(numbers[-2]), total=int(numbers[-1]))
    if set(result) != set('0123') or any(c.get('total') != 86016 for c in result.values()):
        raise RuntimeError('Unexpected NPU layout')
    return result


def metrics(text):
    values = {}
    for line in text.splitlines():
        if not line.startswith('vllm:') or '_info{' in line:
            continue
        name = line.split('{')[0].split()[0][5:]
        if name in ('num_requests_running', 'num_requests_waiting', 'num_preemptions_total',
                    'kv_cache_usage_perc', 'request_success_total', 'prefix_cache_hits_total',
                    'prefix_cache_queries_total'):
            values[name] = values.get(name, 0) + float(line.rsplit(None, 1)[1])
    for name in ('num_requests_running', 'num_requests_waiting', 'num_preemptions_total', 'request_success_total'):
        if name not in values:
            raise RuntimeError('Missing safety counter: ' + name)
    return values


def identity():
    return cmd('docker', 'inspect', '-f', '{{.Id}} {{.State.StartedAt}} {{.RestartCount}} {{.State.Status}}', CFG['container'])


def sample(expected):
    get('/health')
    if identity() != expected:
        raise RuntimeError('Container changed')
    return dict(time=time.time(), cards=cards(cmd('npu-smi', 'info')), **metrics(get('/metrics')))


def snapshot():
    name = CFG['container']
    info = json.loads(cmd('docker', 'inspect', name))[0]
    model, = json.loads(get('/v1/models'))['data']
    if (model['id'], model['root']) != (CFG['model'], CFG['root']) or model['max_model_len'] < 263168:
        raise RuntimeError('Unexpected model')
    probe = '''import sys, json, pathlib, importlib.metadata as m
procs = [p for p in pathlib.Path('/proc').glob('[0-9]*/cmdline') if p.exists()]
args = [p.read_bytes().decode().split(chr(0)) for p in procs]
a, = [v for v in args if 'serve' in v and sys.argv[1] in v]
print(json.dumps(dict(args=a, python=sys.version, cann=str(pathlib.Path('/usr/local/Ascend/cann').resolve()),
    versions={k:m.version(k) for k in ('torch','torch-npu','vllm','vllm-ascend','aiohttp')},
    config=json.loads((pathlib.Path(sys.argv[1])/'config.json').read_text()))))'''
    data = json.loads(cmd(*DOCKER, 'python3', '-B', '-c', probe, CFG['root']))
    args = data['args']
    if args[args.index('--tensor-parallel-size')+1] != '4':
        raise RuntimeError('Not TP4')
    sensitive = re.compile('password|api.key|secret|access.token|authorization|credential', re.I)
    data['args'] = ['[redacted]' if sensitive.search(v) or (i and sensitive.search(args[i-1])) else v for i,v in enumerate(args)]
    data['env'] = [v for v in info['Config']['Env'] if v.partition('=')[0] in (
        'ASCEND_VISIBLE_DEVICES','OMP_NUM_THREADS','VLLM_USE_V1','HCCL_BUFFSIZE','ASCEND_RT_VISIBLE_DEVICES')]
    data['mounts'] = [(m['Source'],m['Destination'],m['RW']) for m in info['Mounts']]
    data['image'] = info['Image']
    data['identity'] = identity()
    data['model'] = {k:model[k] for k in ('id','root','max_model_len')}
    data['cache'] = next(x for x in get('/metrics').splitlines() if x.startswith('vllm:cache_config_info{'))
    for part in ('driver','firmware'):
        data[part] = Path('/usr/local/Ascend',part,'version.info').read_text().splitlines()[0]
    data['spec'] = CFG
    data['scripts'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if p.name in ('worker.py','monitor.py','run_baseline.py')}
    return dict(frozen=data, initial=sample(data['identity']))


if __name__ == '__main__':
    print(json.dumps(snapshot(), indent=2))
