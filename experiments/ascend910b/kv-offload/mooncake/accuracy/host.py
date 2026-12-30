"""Sent over stdin to the ARM host; only the private container is writable."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import time


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def emit(**fields):
    print(json.dumps(fields), flush=True)


def launch(job):
    root = Path.home() / 'workspace/kv-mooncake-910b'
    model = Path.home() / '.cache/modelscope/models/Eco-Tech--Qwen3.6-35B-A3B-w8a8/snapshots/master'
    lock = (root / 'arm-board.lock').open('r')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cpu = job['cpu']
    allowed = sp.check_output(['grep', 'Cpus_allowed_list', '/proc/self/status'], text=True).split()[-1]
    check(allowed == cpu and os.uname().nodename == 'arm-lab', 'wrong host or affinity')
    check(shutil.disk_usage('/').free >= 60 * 2**30, 'disk headroom')
    for file, key in [('config.json', 'model_revision'), ('tokenizer.json', 'tokenizer_revision')]:
        check(hashlib.sha256((model / file).read_bytes()).hexdigest() == job[key], key)
    files = sorted(model.glob('*.safetensors'))
    hashes = sp.check_output(['sha256sum', *map(str, files)], text=True).splitlines()
    digest = hashlib.sha256(''.join(line[:64] + '\n' for line in hashes).encode()).hexdigest()
    check(digest == job['weights_revision'], 'weights changed')
    board = sp.check_output(['npu-smi', 'info'], text=True)
    check('No running processes found in NPU 3' in board and 'OK' in board, board)
    docker = ['sudo', '-n', 'docker']
    gms = job['gms']
    cmd = docker + ['run', '--rm', '-d', '--network', 'none', '--cpuset-cpus', cpu,
                    '--name', 'arm-ruler-' + job['nonce'], '--memory', '48g', '--memory-swap', '48g',
                    '--shm-size', '8g', '--ulimit', 'memlock=-1:-1', '-v', str(model) + ':/model:ro',
                    '-v', '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro']
    cmd += ['--device=/dev/' + d for d in ('davinci3', 'davinci_manager', 'devmm_svm', 'hisi_hdc')]
    for arg in ('OMP_NUM_THREADS=1', 'HCCL_BUFFSIZE=512', 'ASCEND_RT_VISIBLE_DEVICES=0',
                'PYTORCH_NPU_ALLOC_CONF=expandable_segments:True', 'PYTHONHASHSEED=0', 'VLLM_HOST_IP=127.0.0.1',
                'MOONCAKE_CONFIG_PATH=/tmp/mooncake.json', 'MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES=51539607552',
                'MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=51539607552', 'MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=51539607552',
                'MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru', 'MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=2147483648',
                'MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=1', 'MC_STORE_CLIENT_METRIC=1',
                'MC_STORE_CLIENT_METRIC_INTERVAL=2', 'VLLM_SERVER_DEV_MODE=1'):
        cmd.extend(['-e', arg])
    start = 'set -e\n'
    if gms:
        config = dict(metadata_server='P2PHANDSHAKE', protocol='ascend', device_name='',
                      master_server_address='127.0.0.1:50088', global_segment_size='6GB',
                      prefer_alloc_in_same_node=True, enable_ssd_offload=True, ssd_offload_path='/kv',
                      local_buffer_size=67108864, enable_ssd_prefetch=False, ssd_prefetch_cooldown_sec=5)
        start += 'printf %s ' + shlex.quote(json.dumps(config)) + ' >/tmp/mooncake.json\n'
        start += 'python3 -B -c ' + shlex.quote(job['installer']) + ' <<< ' + shlex.quote(job['patch']) + '\n'
        start += ('mooncake_master --port=50088 --rpc_address=127.0.0.1 --client_ttl=120 --promotion_on_hit=false '
                  '--eviction_ratio=0.1 --eviction_high_watermark_ratio=0.5 --default_kv_lease_ttl=2000 '
                  '--enable_offload=true --offload_on_evict=true --offload_force_evict=false >/tmp/master.log 2>&1 &\nsleep 2\n')
    start += 'exec timeout -k 50 2400 ' + ' '.join(map(shlex.quote, job['serve'])) + ' >/tmp/service.log 2>&1'
    cid = sp.check_output(cmd + ['--entrypoint', '/bin/bash', job['image'], '-lc', start], text=True).strip()
    try:
        inspect = sp.check_output(docker + ['inspect', '-f', '{{.HostConfig.CpusetCpus}}', cid], text=True).strip()
        check(inspect == cpu, 'container cpuset')
        emit(container=cid, cpuset=inspect, host_allowed=allowed, board=board, weights=digest)
        for _ in range(240):
            if not sp.call(docker + ['exec', cid, 'python3', '-c', 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:18082/health", timeout=5)'], stderr=sp.DEVNULL, timeout=15):
                break
            check(sp.check_output(docker + ['inspect', '-f', '{{.State.Running}}', cid], text=True).strip() == 'true', 'service exited')
            time.sleep(3)
        else:
            raise RuntimeError('startup timeout')
        proc = sp.Popen(docker + ['exec', '-i', cid, 'python3', '-Bu', '-'], stdin=sp.PIPE)
        proc.communicate(job['client'].encode(), timeout=1800)
        check(proc.returncode == 0, 'client failed')
    finally:
        sp.call(docker + ['logs', cid], stdout=2)
        for file in ['service'] + (['master'] if gms else []):
            sp.call(docker + ['exec', cid, 'cat', '/tmp/' + file + '.log'], stdout=2)
        sp.check_call(docker + ['stop', '-t', '40', cid], stdout=sp.DEVNULL)
