"""Validate complete B0 cells before reusing them after a scheduled process rotation."""
import argparse
import json
from pathlib import Path


def previous_cell(root, name):
    p=root/'cells'/name
    if not (p/'summary.json').exists():return False
    n,o,c=name.replace('-c','-').split('-'); n,o,c=map(int,(n,o,c))
    cfg=json.loads((root/'container.json').read_bytes())[0];m=json.loads((p/'manifest.json').read_bytes());s=json.loads((p/'summary.json').read_bytes());rr=[json.loads(line) for line in (p/'requests.jsonl').read_text().splitlines()]
    assert cfg['Id']==m['container'] and cfg['Image']==m['image']=='sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802'
    assert m['cell']==dict(input_tokens=n,output_tokens=o,concurrency=c,requests=max(30,5*c)) and m['scope']=='quick' and m['domain']=='mixed-domain'
    assert m['source_sha']=='9c29c6eaf19e2bb92b9f248f5a9e1b1d8a07671c12174b75691d3d9f521dd2c5' and m['client_sha']=='9cf0f7100af3609fd0a9077396519765c77557a574bfff8b70a0bbdaeb3b9451'
    assert s['ok']==s['attempted']==len(rr)==max(30,5*c) and s['full_concurrency_seen'] and s['observed']['graph_steps']==0 and all(r['ok'] and r['received']==o for r in rr)
    return True

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell');a=p.parse_args();print('reuse' if previous_cell(a.root,a.cell) else 'measure')
