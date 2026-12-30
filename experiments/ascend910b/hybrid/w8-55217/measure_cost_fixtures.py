"""Execute frozen jobs within one serial NPU container. No attempt to train on heldout."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('plan',type=Path);p.add_argument('out',type=Path);a=p.parse_args();jobs=json.loads((a.plan/'schedule.json').read_text())['measure'];os.environ['W8_RANKS']=str(a.plan/'ranks.json');results=[]
for j in jobs:
    trace=a.root/j['file'];assert hashlib.sha256(trace.read_bytes()).hexdigest()==j['fixture_sha'];os.environ['W8_TRACE']=str(trace);dest=a.out/(trace.stem+'.json');assert not dest.exists();subprocess.run([sys.executable,'/probe/matched_ph_w8.py',str(j['rows']),str(dest)],check=True);m=json.loads(dest.read_text());assert m['fixture_sha']==j['fixture_sha'] and m['cold_routes']==j['cold_routes'] and m['expected_misses']==j['unique_cold'];results.append(dict(**j,page_us=m['timing']['P_pinned']['p50_us'],hybrid_us=m['timing']['H1']['p50_us'],both_verified=True));(a.out/'costs.json').write_text(json.dumps(results,indent=2))
