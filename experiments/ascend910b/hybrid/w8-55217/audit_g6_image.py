"""Read version/config contracts from the exact G6 image; never claim an NPU run."""
import importlib.metadata as m,importlib.util,json,sys
from pathlib import Path

def inspect():
    report={'python':sys.version,'distributions':{},'sources':{},'cann_manifests':{}}
    for key in ('vllm','vllm-ascend','torch','torch-npu'):
        d=m.distribution(key);report['distributions'][key]=d.version
        if key not in ('vllm','vllm-ascend'):continue
        tokens=('return_token_ids','prompt_token_ids','cudagraph_capture_sizes','qwen3_5_mtp','qwen3_next_mtp','FULL_DECODE_ONLY')
        # Only report actual lines in serving/config/model modules; file inventory is
        # not sufficient to establish support for this model on this device.
        module=importlib.util.find_spec(key.replace('-','_'));package=Path(next(iter(module.submodule_search_locations)));report.setdefault('package_root',{})[key]=str(package)
        paths=sorted(p for p in package.rglob('*.py') if any(w in str(p.relative_to(package)) for w in ('protocol','serving_completion','speculative','compilation','qwen3_5_mtp','qwen3_next_mtp')));matches={t:[] for t in tokens};assert paths
        for p in paths:
            if not p.is_file():continue
            for i,line in enumerate(p.read_text(errors='replace').splitlines(),1):
                for t in tokens:
                    if t in line and len(matches[t])<8:matches[t].append(dict(file=str(p),line=i,excerpt=line.strip()[:200]))
        report['sources'][key]=matches
    root=Path('/usr/local/Ascend');report['cann_directories']=sorted(p.name for p in root.iterdir());
    for p in [root/'latest/version.cfg',root/'ascend-toolkit/latest/version.cfg',*root.glob('cann-*/version.cfg'),*root.glob('cann-*/x86_64-linux/ascend_toolkit_install.info')]:
        if p.is_file():report['cann_manifests'][str(p)]=p.read_text(errors='replace')[:2048]
    return report
if __name__=='__main__':print(json.dumps(inspect(),indent=2))
