"""在实验容器CPU上冻结两条128-token聊天输入，禁止联网或改写原权重。"""
import datetime
import hashlib
import json
import pathlib
from transformers import AutoTokenizer

root=pathlib.Path('/experiment/evidence')
model=pathlib.Path('/models/35b')
out=root/'e1-smoke-inputs.json'
assert not out.exists(), 'frozen inputs already exist'
tokenizer=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
prompts=[]
for i,subject in enumerate(['Explain how an LRU cache works.','Explain how to measure inference throughput.']):
    text=tokenizer.apply_chat_template([{'role':'user','content':subject+' Experiment identifier '+str(i)+'. Give an accurate concise answer. '*70}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=tokenizer.encode(text,add_special_tokens=False)
    # Keep the final assistant marker/thinking-disabled suffix. Never decode/reencode.
    assert len(ids)>128
    prompts.append(ids[:96]+ids[-32:])
payload=json.dumps(prompts,separators=(',',':')).encode()
out.write_bytes(payload)
freeze={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':'E1 smoke, excluded from formal matrix','input_tokens':128,'input_sha256':hashlib.sha256(payload).hexdigest(),'engine_launch':json.loads((root/'e1-launch.json').read_bytes()),'tokenizer_files':{},'subjects':['LRU cache','throughput'],'thinking':False,'slicing':'96 prefix IDs + 32 final IDs, no roundtrip'}
for name in ['config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja']:
    f=model/name
    if f.is_file(): freeze['tokenizer_files'][name]=hashlib.sha256(f.read_bytes()).hexdigest()
(root/'e1-smoke-freeze.json').write_text(json.dumps(freeze,indent=2))
print(json.dumps({'input_sha256':freeze['input_sha256'],'lengths':[len(p) for p in prompts]}))
