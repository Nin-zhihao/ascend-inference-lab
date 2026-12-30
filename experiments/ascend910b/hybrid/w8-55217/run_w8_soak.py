"""Closed-loop alternating C8/C16 load for the separately qualified eager G5 candidate."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request
from w8_service_cell import MANIFEST,send


def main():
    dataset,out=map(Path,sys.argv[1:]);raw=(dataset/'manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==MANIFEST
    name='mixed-domain-1024.json';data=(dataset/name).read_bytes();seal=hashlib.sha256(data).hexdigest();assert seal==json.loads(raw)['files'][name]['sha256'];inputs=json.loads(data);assert len(inputs)>=320 and all(len(row)==1024 for row in inputs)
    goal=32
    def burst(pool,c,seq,log):
        for row in pool.map(send,((i,inputs[i%len(inputs)],goal) for i in range(seq,seq+c))):
            record={k:row.get(k) for k in ('seq','ok','received','ids_sha256','ttft','tpot_ms','e2e','start','end','error')};record['target_concurrency']=c
            log.write(json.dumps(record)+'\n');log.flush()
            if not row['ok'] or row['received']!=goal:raise ValueError(record)
    with concurrent.futures.ThreadPoolExecutor(16) as pool, (out/'soak-warmup.jsonl').open('x') as warm:
        burst(pool,8,0,warm);burst(pool,16,8,warm)
        with (out/'soak-requests.jsonl').open('x') as log:
            measured=0;rounds=0;start=time.time();(out/'stability-active').touch(exist_ok=False)
            try:
                while measured<1000 or time.time()-start<3600 or rounds%2:
                    c=8 if rounds%2==0 else 16
                    burst(pool,c,measured,log);measured+=c;rounds+=1
            finally:(out/'stability-active').unlink(missing_ok=True)
            end=time.time()
    with urllib.request.urlopen('http://127.0.0.1:18082/health',timeout=30) as resp:assert resp.status==200
    (out/'soak-window.json').write_text(json.dumps(dict(start=start,end=end,requests=measured,rounds=rounds,input_sha=seal,input_tokens=1024,output_tokens=goal,pattern='repeat C8 then C16 bursts, closed loop, 24 warm-up requests excluded'),indent=2))


if __name__=='__main__':main()
