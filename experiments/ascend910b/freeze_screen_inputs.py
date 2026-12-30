"""Freeze E4 screening inputs, disjoint from G1 and final E5 validation prompts."""
import hashlib
import json
import pathlib
from transformers import AutoTokenizer

root=pathlib.Path('/experiment/evidence/e4-screen-inputs')
assert not root.exists()
root.mkdir()
tokenizer=AutoTokenizer.from_pretrained('/models/35b',local_files_only=True)
topics=['geology','astronomy','accounting','literature','oceanography','music theory','transport','database design',
        'algebra','robotics','history','statistics','electric circuits','gardening','physics','architecture']
manifest={'phase':'E4 screening only, excluded from final verification','input_length':1024,'requests_per_dataset':40,
          'output_tokens':1024,'concurrency':8,'files':{}}
for domain in ('same-domain','mixed-domain'):
    prompts=[]
    for i in range(40):
        topic='cache eviction policies' if domain=='same-domain' else topics[i%len(topics)]
        subject=f'Candidate screening case S-{i:04d}: write a detailed tutorial about {topic}. '
        subject+=' '.join(f'Section {j}: explain a distinct practical example and its limitations.' for j in range(200))
        text=tokenizer.apply_chat_template([{'role':'user','content':subject}],tokenize=False,enable_thinking=False,add_generation_prompt=True)
        ids=tokenizer.encode(text,add_special_tokens=False)
        assert len(ids)>1024
        prompts.append(ids[:992]+ids[-32:])
    out=root/(domain+'.json');out.write_text(json.dumps(prompts,separators=(',',':')),encoding='utf-8')
    manifest['files'][domain]={'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest))
