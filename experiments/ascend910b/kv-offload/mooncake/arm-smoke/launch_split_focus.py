"""Print the self-contained ARM launcher or a container client to stdout.

Launch: python -B launch_split_focus.py server | ssh HOST 'python3 -B -u -'
Client: python -B launch_split_focus.py client | ssh HOST 'sudo -n docker exec -i arm-gms-split-focus python3 -B -u -'
Pass cross, repeat or reverse after the final dash for the targeted follow-ups.
Use offload and offload-client for the fixed patch without the A/B probe.
"""
from pathlib import Path
import sys


def emit(target):
    folder = Path(__file__).resolve().parent
    if target in ('client', 'offload-client'):
        common = (folder/'native_focus.py').read_text(encoding='utf8').split('def run(k, idx, nonce):')[0]
        client = (folder/'split_focus.py').read_text(encoding='utf8').replace('from native_focus import metrics', common)
        if target == 'offload-client':
            helpers = client.split('def run(k, mode, trial,')[0]
            client = (folder/'offload_verify.py').read_text(encoding='utf8').replace(
                'from split_focus import metrics, post, reset_local', helpers)
        print(client)
    elif target in ('server', 'offload'):
        installer = 'split_trace.py' if target == 'server' else 'apply_align.py'
        trace = (folder/installer).read_text(encoding='utf8')
        diff = (folder.parent/'patches/arm-gms-align.diff').read_text(encoding='utf8')
        print(f'trace = {trace!r}\ndiff = {diff!r}')
        print(ARM_HOST)
    else:
        raise SystemExit('expected server, client, offload or offload-client')


ARM_HOST = r"""
from pathlib import Path
import fcntl
import shlex
import subprocess as sp

root = Path.home() / 'workspace/kv-mooncake-910b'
lock = (root/'arm-board.lock').open('r')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
assert 'No running processes found in NPU 3' in sp.check_output(['npu-smi', 'info'], universal_newlines=True)
image = 'sha256:3304b8b9aa57df890ccdf519795ec60d5317b1c1afbb985cf2e50d59cedc48ab'
case64 = root/'arm-smoke/E5-64k-n24-c8-S3-fixed-GMS-r1-5ln76dat'
case16 = root/'arm-smoke/E5-16k-n32-c16-S3-fixed-GMS-r1-uwefdjsk'
model = Path.home()/'.cache/modelscope/models/Eco-Tech--Qwen3.6-35B-A3B-w8a8/snapshots/master'
cmd = ['sudo', '-n', 'docker', 'run', '--rm', '-i', '--network', 'none', '--name', 'arm-gms-split-focus',
       '--memory', '48g', '--memory-swap', '48g', '--shm-size', '8g', '--ulimit', 'memlock=-1:-1']
cmd += ['--device=/dev/' + d for d in ('davinci3', 'davinci_manager', 'devmm_svm', 'hisi_hdc')]
for src, dst in [(model, '/model'), ('/usr/local/Ascend/driver', '/usr/local/Ascend/driver'),
                 (root/'long-v2/data', '/inputs'), (case64, '/case64'), (case16, '/case16')]:
    assert Path(src).is_dir()
    cmd.extend(['-v', f'{src}:{dst}:ro'])
for arg in ('OMP_NUM_THREADS=1', 'HCCL_BUFFSIZE=512', 'ASCEND_RT_VISIBLE_DEVICES=0',
            'PYTORCH_NPU_ALLOC_CONF=expandable_segments:True', 'PYTHONHASHSEED=0', 'VLLM_HOST_IP=127.0.0.1',
            'MOONCAKE_CONFIG_PATH=/case64/mooncake.json', 'MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES=51539607552',
            'MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=51539607552', 'MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=51539607552',
            'MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru', 'MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=2147483648',
            'MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=1', 'MC_STORE_CLIENT_METRIC=1',
            'MC_STORE_CLIENT_METRIC_INTERVAL=2', 'VLLM_SERVER_DEV_MODE=1'):
    cmd.extend(['-e', arg])
startup = 'set -e\npython3 -B -c ' + shlex.quote(trace) + '\n' + r'''
mooncake_master --port=50088 --rpc_address=127.0.0.1 --client_ttl=120 --promotion_on_hit=false --eviction_ratio=0.1 --eviction_high_watermark_ratio=0.5 --default_kv_lease_ttl=2000 --enable_offload=true --offload_on_evict=true --offload_force_evict=false >/tmp/master.log 2>&1 &
sleep 2
exec timeout -k 50 1500 vllm serve /model --host 127.0.0.1 --port 18082 --served-model-name /model --tensor-parallel-size 1 --quantization ascend --max-model-len 135168 --max-num-seqs 8 --max-num-batched-tokens 4096 --enable-prefix-caching --mamba-cache-mode align --seed 42 --cudagraph-metrics --kv-cache-memory-bytes 15032385536 --shutdown-timeout 20 --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2,"enforce_eager":true}' --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[3,6,9,12,15,18,21,24]}' --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backend":"mooncake","lookup_rpc_port":"0","load_async":false}}'
'''
cmd += ['--entrypoint', '/bin/bash', image, '-lc', startup]
raise SystemExit(sp.run(cmd, input=diff.encode()).returncode)
"""

if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('select server, client, offload or offload-client')
    emit(sys.argv[1])
