from pathlib import Path
import json, tarfile, hashlib,sys
from audit_capacity_archives import check_cell
root=Path(sys.argv[1]); a=root/'candidate-first6.tgz'; digest=hashlib.sha256(a.read_bytes()).hexdigest(); assert digest=='8842e5009c6a5ed11ab35c653b4f7b355e11b4a498667ea9de1a1e9fddaaa9de'; env=json.loads((root/'anchor-audit.json').read_bytes())['envelope']; out={}
with tarfile.open(a) as b:
 for name in b.getnames():
  if name.endswith('/cell.json'):
   cell=check_cell(b,name.rsplit('/',1)[0],env);out[cell['c']]=cell
assert set(out)=={1,2,4,6,8,12} and len({c['container'] for c in out.values()})==1
(root/'candidate-first6.json').write_text(json.dumps(dict(archive_sha256=digest,envelope=env,cells=out),indent=2));print([(c,round(x['committed_tok_s'],2),x['exceeded']) for c,x in sorted(out.items())]);
