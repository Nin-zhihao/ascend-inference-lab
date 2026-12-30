"""Sequential fixed-prefix G1 dataset, JSON report + baseline raw logits on the host."""
import argparse
import base64
import hashlib
import json
import pathlib
import re
import time
import urllib.request

ROOT=pathlib.Path('/experiment/evidence')


def post(route, data, timeout):
    req=urllib.request.Request('http://127.0.0.1:18081/'+route,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        return json.load(response)


def protocol(text):
    try:
        obj=json.loads(text)
    except ValueError:
        return {'json':False,'pass':False,'positive':False}
    if not isinstance(obj,dict):return {'json':True,'pass':False,'positive':False}
    box=obj.get('bbox');detected=obj.get('detected')
    valid_box=(isinstance(box,list) and len(box)==4 and all(type(num) in (int,float) for num in box)
               and 0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000)
    return {'json':True,'pass':type(detected) is bool and obj.get('label')=='火焰' and (valid_box if detected else box is None),
            'positive':detected is True and valid_box}


def image_payload(row, prompt):
    frame=pathlib.Path('/experiment/g1-frames')/row['filename']
    raw=frame.read_bytes();assert hashlib.sha256(raw).hexdigest()==row['sha256']
    return {'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(raw).decode()}},
                                                {'type':'text','text':prompt}]}],
            'chat_template_kwargs':{'enable_thinking':False}}


def run(mode, selection, limit, prefix='', only_layer_traces=False):
    manifest=ROOT/'g1-frozen.json'
    encoded=manifest.read_bytes();frozen=json.loads(encoded)
    data_sha=hashlib.sha256(encoded).hexdigest()
    types=['text','image'] if selection=='both' else [selection]
    for kind in types:
        for spec in frozen[kind][:limit]:
            if only_layer_traces and not spec['layer_trace']:continue
            name=prefix+spec['name'];steps=spec['steps']
            ref='g1-b0-'+name if mode=='candidate' else None
            out='g1-'+mode+'-'+name
            p=ROOT/('e3-logits-'+out)
            if (p/'sample.json').exists():continue
            if p.exists():raise RuntimeError('partial evidence exists for '+out+'; keep it and use a fresh prefix')
            ref_path=ROOT/('e3-logits-'+str(ref))
            fixed=None if ref is None else json.loads((ref_path/'observed.json').read_bytes())['argmax']
            post('collective_rpc',{'method':'arm_logit_probe','kwargs':{'name':out,'forced_ids':fixed,'steps':steps,
                 'reference':ref,'layer_trace':spec['layer_trace'],'save_logits':True,
                 'sample_contract':{'input_set_sha256':data_sha,'sample':spec['name'],'modality':kind}}},60)
            route='v1/completions' if kind=='text' else 'v1/chat/completions'
            content={'prompt':spec['ids']} if kind=='text' else image_payload(spec,frozen['image_prompt'])
            payload={'model':'strata-baseline-35b','temperature':0,'seed':42,'max_tokens':steps,'ignore_eos':True,**content}
            t=time.monotonic();res=post(route,payload,600)
            assert res['usage']['completion_tokens']==steps
            assert json.loads((p/'observed.json').read_bytes())['steps']==steps
            if kind=='text':assert res['usage']['prompt_tokens']==len(spec['ids'])
            if ref is not None:
                base=json.loads((ref_path/'sample.json').read_bytes())
                assert res['usage']['prompt_tokens']==base['usage']['prompt_tokens']
            record={'mode':mode,'spec':spec,'usage':res['usage'],'request_response':res,'teacher_wall_s':time.monotonic()-t,
                    'input_set_sha256':data_sha}
            if kind=='image' and not only_layer_traces:
                free=post(route,{**payload,'max_tokens':128,'ignore_eos':False},600)
                text=free['choices'][0]['message'].get('content') or ''
                unwrapped=re.fullmatch(r'\s*```(?:json)?\s*(.*?)\s*```\s*',text,re.I|re.S)
                record.update(free_response=free,raw_protocol=protocol(text),unwrapped_protocol=protocol(unwrapped.group(1) if unwrapped else text))
            (p/'sample.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
            print(out,'done',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('b0','candidate'))
    p.add_argument('--kind',default='both',choices=('both','text','image'))
    p.add_argument('--limit',type=int)
    p.add_argument('--prefix',default='')
    p.add_argument('--only-layer-traces',action='store_true')
    a=p.parse_args();run(a.mode,a.kind,a.limit,a.prefix,a.only_layer_traces)
