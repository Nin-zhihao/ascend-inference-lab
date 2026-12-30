"""Observe progress and lower-bound device/host state separately from performance claims."""
import json
import pathlib
import subprocess

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
subprocess.run(['sudo','-n','python3',str(root/'g1_progress_remote.py')],check=True)
run=['sudo','-n','docker','inspect','--format','{{.State.Running}}','qwen38-27b-vllm','strata-910b-e0-20261116']
states=subprocess.check_output(run).decode().splitlines()
stats=subprocess.check_output(['npu-smi','info']).decode(errors='replace')
mem=next(row for row in pathlib.Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
print(json.dumps({'production_running':states[0],'experiment_running':states[1],
                  'mem_available':mem,'npu':next(row.strip() for row in stats.splitlines() if '0000:03:00.0' in row)}))
