"""Freeze workload-separated route fixtures before observing any routes/costs for them."""
import argparse,hashlib,json
from pathlib import Path
from transformers import AutoTokenizer

def main():
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('out',type=Path);args=p.parse_args();tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False);root=Path(args.model);weights_index=hashlib.sha256((root/'quant_model_weights.safetensors.index.json').read_bytes()).hexdigest();assert weights_index=='375cade0403985c0d95be2225cde65e6c71770734254345de1d918e9c68da038';result={'checkpoint_index_sha256':weights_index,'split_rule':'disjoint source tasks and token sequences; never fit costs or popularity on heldout','splits':{}};seen=set()
    themes={'tune':['Compute the total ordered quantity from these purchase entries.', 'Categorize the following help desk tickets by severity.', 'Summarize these hourly temperature readings.', 'Explain the change in inventory quantities.'], 'heldout':['从以下列车时刻表中选出最早的可行换乘。','Write a unit test for the parser illustrated by the examples.', 'Identifiez les incohérences dans ce journal de maintenance.', 'Explain the differences among these four astronomical observations.']}
    for split,topics in themes.items():
        rows=[]
        for i in range(32):
            lines=[topics[i%len(topics)]]
            for j in range(8):
                k=i*8+j
                details=(f'PO-{k:04}: {3+k%17} units at {15+k%31} each.',f'Queue {k}: item {k%9} has been waiting {k%7+1} hours.',f'Station {k%13}, hour {j+6}: {k%26} degrees.',f'Warehouse {k%7}: received {k%19+2}, dispatched {k%11+1}.') if split=='tune' else (f'车次 G{k+100}，抵达 {8+j:02}:{k%60:02}，下一班间隔 {6+k%14} 分钟。',f'parse("v{k}.{j}") -> ({k}, {j}); empty field at column {k%5}.',f'Lot {k} : pression {10+k%17} bar, date de contrôle {j+1}/11.',f'Object {k}: wavelength {430+k%250} nm, time {j+1} ms.')
                lines.append(details[i%4])
            text='\n'.join(lines);ids=tok.apply_chat_template([dict(role='user',content=text)],tokenize=True,enable_thinking=False,add_generation_prompt=True);ids=ids['input_ids'] if isinstance(ids,dict) or hasattr(ids,'keys') else ids;assert tuple(ids) not in seen;seen.add(tuple(ids));rows.append(dict(case=f'{split}-{i:03}',text=text,input_ids=ids))
        result['splits'][split]=rows
    result['batches']=[dict(split=split,concurrency=c,cases=[r['case'] for r in result['splits'][split][offset:offset+c]],new_tokens=8) for split in themes for c,offset in [(1,0),(4,1),(8,5),(16,13)]]
    with args.out.open('x') as out:json.dump(result,out,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
