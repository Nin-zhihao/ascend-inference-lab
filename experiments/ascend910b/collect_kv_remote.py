"""Collect supported read-only worker RPC, persist unmodified JSON response."""
import json
import pathlib
import sys
import urllib.request

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116/evidence')
method=sys.argv[1] if len(sys.argv)>1 else 'describe_frozen_kv'
name=sys.argv[2] if len(sys.argv)>2 else 'e1-kv-storage.json'
assert method in ('describe_frozen_kv','describe_routed_offload')
assert pathlib.Path(name).name==name and name.endswith('.json')
out=root/name
assert not out.exists()
body={'method':method,'timeout':60}
req=urllib.request.Request('http://127.0.0.1:18081/collective_rpc',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=70) as response:
    raw=response.read()
out.write_bytes(raw)
print(json.dumps({'method':method,'path':str(out),'bytes':len(raw)}))
