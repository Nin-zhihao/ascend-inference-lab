"""Freeze disjoint G1 text inputs and the first 100 historical unique images."""
import hashlib
import itertools
import json
import pathlib

from transformers import AutoTokenizer

ROOT=pathlib.Path('/experiment/evidence')
OUT=ROOT/'g1-frozen.json'
assert not OUT.exists()
TOKENIZER=AutoTokenizer.from_pretrained('/models/35b',local_files_only=True)
subjects=('hash tables','river erosion','public transit','battery chemistry','Newtonian mechanics',
          'ocean circulation','French literature','soil erosion','databases','music theory',
          'linear algebra','plant cells','weather forecasting','astronomy','operating systems',
          'network routing','logic puzzles','numerical integration','civil engineering','project planning')
forms=('Describe a common misconception about {} and give one counterexample.',
       'Explain the simplest useful model of {} to a new student.',
       'Give a worked example that illustrates a practical trade-off in {}.',
       'How would you test whether a claim about {} is correct?',
       'Compare two approaches to solving a problem in {}.',
       'Write three brief questions that would test understanding of {}.',
       'Explain what can go wrong when beginners use {}.',
       'Outline a small project to learn more about {}.',
       'Define a core term from {} and give a non-example.',
       'Describe an example separating short-term and long-term effects in {}.')
text=[]
for i,(subject,form) in enumerate(itertools.product(subjects,forms)):
    rendered=TOKENIZER.apply_chat_template([{'role':'user','content':form.format(subject)}],tokenize=False,enable_thinking=False,add_generation_prompt=True)
    ids=TOKENIZER.encode(rendered,add_special_tokens=False)
    text.append({'name':f'text-{i:03d}','ids':ids,'steps':32,'layer_trace':i%50==0})
frames=sorted(pathlib.Path('/experiment/g1-frames').glob('frame-*.jpg'))[:100]
assert len(frames)==100
images=[{'name':f'image-{i:03d}','filename':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
         'steps':32,'layer_trace':i%25==0} for i,path in enumerate(frames)]
assert len({record['sha256'] for record in images})==100
out={'text':text,'image':images,'image_prompt':'识别图片中是否存在明火。只输出一个JSON对象，不要解释或代码围栏：{"detected":true或false,"label":"火焰","bbox":[x1,y1,x2,y2]}。有明火时返回主要火焰的框，坐标归一化到0至1000；没有时bbox为null。','settings':{'thinking':False,'temperature':0,'ignore_eos_teacher':True,'concurrency':1,'free_image_tokens':128}}
OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'text':len(text),'image':len(images),'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest()}))
