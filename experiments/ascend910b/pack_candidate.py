"""Make a reproducible source overlay for the fixed upstream v0.30.0 checkout."""
import hashlib
import json
import pathlib
import subprocess
import zipfile

root=pathlib.Path(__file__).resolve().parents[2]
repo=root/'references/vllm-ascend-v030'
baseline='c09d3e20b9c45c80b34ae3781440d90904a44023'
assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==baseline
files=[repo/'vllm_ascend/ascend_config.py',repo/'vllm_ascend/quantization/configs/modelslim_config.py',
       *sorted((repo/'vllm_ascend/expert_offload').glob('*.py')),
       *sorted((repo/'tests/ut/expert_offload').glob('*.py'))]
manifest={'base_commit':baseline,'files':{p.relative_to(repo).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
out=root/'experiments/ascend910b/evidence/strata-candidate-source.zip'
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as artifact:
    for p in files:
        name=p.relative_to(repo).as_posix()
        record=zipfile.ZipInfo(name,date_time=(2026,11,16,0,0,0))
        record.compress_type=zipfile.ZIP_DEFLATED
        artifact.writestr(record,p.read_bytes())
    manifest_entry=zipfile.ZipInfo('strata-source-manifest.json',date_time=(2026,11,16,0,0,0))
    artifact.writestr(manifest_entry,json.dumps(manifest,indent=2).encode())
print(json.dumps({'file':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'files':len(files)}))
