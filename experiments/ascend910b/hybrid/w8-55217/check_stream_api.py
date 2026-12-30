"""One fixed-image SSE token parity check against /generate. Never use as a throughput result."""
import argparse,hashlib,json,sys,time,urllib.request
from pathlib import Path
from w8_service_cell import send

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('source',type=Path);a=p.parse_args();raw=a.source.read_bytes();assert hashlib.sha256(raw).hexdigest()=='4098ff12b00fffba7ffb0a7d8dce7afa8bb0ec7695e637ab0f7f5d18c94d95ed';ids=json.loads(raw)[0];goal=8
    payload=dict(input_ids=ids,sampling_params=dict(temperature=0,max_new_tokens=goal,ignore_eos=True));req=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(payload).encode(),{'Content-Type':'application/json'});ref=json.load(urllib.request.urlopen(req,timeout=240));r=send((0,ids,goal));(a.out/'stream-api.json').write_text(json.dumps(dict(row=r,native_ids=ref['output_ids']),indent=2)); assert r['ok'] and r['ids_sha256']==hashlib.sha256(json.dumps(ref['output_ids']).encode()).hexdigest(),r
if __name__=='__main__':main()
