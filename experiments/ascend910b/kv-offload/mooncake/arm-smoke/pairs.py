"""Run paired GM/GMS cells serially on arm-lab."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
failed = []
for shape in sys.argv[1:] or ['16k-n32-c16', '64k-n24-c8']:
    ref = None
    for arm in ['GM', 'GMS']:
        cell = f'E3-{shape}-S3-fixed-{arm}-r0'
        env = dict(os.environ, ARM_CELL=cell)
        if ref:
            env['ARM_REF'] = str(ref)
        prior = set(root.glob(cell+'-*'))
        ret = subprocess.run([sys.executable, '-u', str(root/'run.py')], env=env)
        if ret.returncode:
            failed.append(cell)
            print('Failed:', cell, flush=True)
            break
        ref, = set(root.glob(cell+'-*')) - prior
        result = json.loads((ref/'summary.json').read_text())
        if result['errors'] or result.get('performance_valid') is False:
            failed.append(cell)
            print('Invalid:', cell, flush=True)
            break

if failed:
    sys.exit('Incomplete: ' + ', '.join(failed))
