"""将本轮已知小版本按原始manifest SHA归档；不改写历史manifest。"""
import hashlib
import json
import pathlib

root=pathlib.Path(__file__).parent
current=(root/'benchmark.py').read_text(encoding='utf-8')
previous=''.join(line for line in current.splitlines(keepends=True) if not any(fragment in line for fragment in ["'benchmark.source.py'","'inputs.json').write_bytes","'freeze.json').write_bytes"]))
pre_utf8=previous.replace(".open('w',encoding='utf-8')", ".open('w')")
variants=[previous,pre_utf8]
# The first smoke run predates explicit encoding and source archiving.
for run in (root/'evidence').iterdir():
    if not run.is_dir() or not (run/'manifest.json').exists(): continue
    manifest=json.loads((run/'manifest.json').read_bytes())
    expected=manifest['script_sha256']
    matches=[v.encode('utf-8') for v in variants if hashlib.sha256(v.encode('utf-8')).hexdigest()==expected]
    if matches:
        target=run/'benchmark.source.py'
        if target.exists(): assert target.read_bytes()==matches[0]
        else: target.write_bytes(matches[0])
        print(run.name,expected,'verified')
    else:
        print(run.name,expected,'not reconstructed; retain hash only')
