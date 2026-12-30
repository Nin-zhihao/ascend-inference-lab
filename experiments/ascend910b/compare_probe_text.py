"""Compare exact requests and free-generation text; diagnostic only, not G1."""
import json
import pathlib
import sys


def read(directory):
    records={}
    for line in (directory/'requests.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        data=''.join(choice.get('text','') for event in row['events'] for choice in event['data'].get('choices',[]))
        records[row['sequence']]={'text':data,'usage':row['usage'],'error':row['error']}
    return records


if __name__=='__main__':
    a,b,out=map(pathlib.Path,sys.argv[1:])
    first=read(a);second=read(b)
    assert first.keys()==second.keys()
    disagreements=[]
    for key in sorted(first):
        if first[key]!=second[key]:
            disagreements.append({'sequence':key,'baseline':first[key],'candidate':second[key]})
    result={'count':len(first),'exact_text_usage':len(first)-len(disagreements),
            'disagreements':disagreements,'is_teacher_forced_logit_gate':False}
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='disagreements'}))
