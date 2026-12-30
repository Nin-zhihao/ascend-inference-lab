"""E1正式启动参数探针，生成16条固定1024-token样本；不用作E5筛选/验证。"""
import hashlib
import json
import pathlib
import sys
from transformers import AutoTokenizer

root=pathlib.Path('/experiment/evidence')
out=root/'e1-paired-inputs.json'
phase=sys.argv[1]
assert phase in ('formal-eager','formal-graph','fixed-kv-eager') or phase.startswith('e3-candidate-')
prefix=phase if phase.startswith('e3-candidate-') else 'e1-'+phase
config=root/(prefix+'-launch.json')
manifest=root/(prefix+'-freeze.json')
assert not manifest.exists()
if not out.exists():
    tokenizer=AutoTokenizer.from_pretrained('/models/35b',local_files_only=True)
    subjects=['sorting','photosynthesis','supply chains','ocean tides','thermodynamics','graphs','Python imports','history','first aid','magnetism','drainage','filesystem','bandwidth','astronomy','music','geology']
    prompts=[]
    for sequence,subject in enumerate(subjects):
        text='Problem '+str(sequence)+': discuss '+subject+'. '+' '.join('Explain a different example, with a concrete consequence, in section '+str(j)+'.' for j in range(180))
        rendered=tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,enable_thinking=False,add_generation_prompt=True)
        ids=tokenizer.encode(rendered,add_special_tokens=False)
        assert len(ids)>1024
        prompts.append(ids[:992]+ids[-32:])
    out.write_bytes(json.dumps(prompts,separators=(',',':')).encode())
data=out.read_bytes()
assert len(json.loads(data))==16 and all(len(i)==1024 for i in json.loads(data))
manifest.write_text(json.dumps({'phase':'E1 paired configuration probe only','input_tokens':1024,'input_sha256':hashlib.sha256(data).hexdigest(),'engine_launch':json.loads(config.read_bytes()),'thinking':False},indent=2))
