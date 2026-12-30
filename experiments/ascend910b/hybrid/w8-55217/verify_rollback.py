"""Validate complete ID-guarded restoration from candidate to independent B0 process."""
import argparse,hashlib,json,re
from pathlib import Path

def state(root):return json.loads((root/'final-state.json').read_text())
def load(p):return json.loads(p.read_text())
def main():
    p=argparse.ArgumentParser();p.add_argument('p',type=Path);p.add_argument('base',type=Path);p.add_argument('ref',type=Path);a=p.parse_args();candidate,restored=a.p,a.base
    c,b=[load(r/'container.json')[0] for r in (candidate,restored)];assert c['Id']!=b['Id'] and c['Id']==(candidate/'container.txt').read_text().strip() and b['Id']==(restored/'container.txt').read_text().strip();assert c['Image']==Path('p-eager-build.HEwt1n/image.id').read_text().strip() and b['Image']=='sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802';assert state(candidate)['Status']=='exited' and state(candidate)['ExitCode']==0 and not state(candidate)['OOMKilled'];assert 'No running processes' in (candidate/'npu-after.txt').read_text();assert 'No running processes' in (restored/'npu-before.txt').read_text()
    model=lambda i:next(m for m in i['Mounts'] if m['Destination']=='/model'); assert model(b)['Source']==model(c)['Source'] and not model(b)['RW'] and not model(c)['RW'];assert state(candidate)['FinishedAt']<b['Created'];resp=load(restored/'response.json');ref=load(a.ref/'response.json');assert resp['output_ids']==ref['output_ids'] and load(restored/'short-response.json')['text'].strip()=='4';log=(restored/'server.log').read_text(errors='replace');assert 'STRATA_FORWARD' not in log and 'GET /health HTTP/1.1" 200' in log;assert 'No running processes' in (restored/'npu-after.txt').read_text()
    print(json.dumps(dict(candidate=c['Id'],base=b['Id'],verified_request_tokens=len(resp['output_ids']),short_answer='4',same_readonly_checkpoint=True,final_npu_idle=True,baseline_health=True),indent=2))
if __name__=='__main__':main()
