"""Derive graph-only soak launcher from the exact previously verified same-candidate G2 recipe."""
import hashlib,sys
from pathlib import Path
b,out=map(Path,sys.argv[1:3]);raw=b.read_bytes();s=raw.decode()
if sys.argv[3:]==['reuse']:
    from prepare_reuse_qualification import HASHES, IMAGE
    original=Path('run_graph_g2_chunk16k.sh').read_bytes();assert hashlib.sha256(original).hexdigest()==HASHES['g2']
    assert IMAGE in s and '--chunked-prefill-size 16384 --mem-fraction-static 0.7731040624999999' in s and 'STRATA_W8_REUSE_PREFILL=1' in s
elif sys.argv[3:]:raise ValueError('unknown candidate')
else:assert hashlib.sha256(raw).hexdigest()=='3bf894beb3d6a6e0e0171340a933f8a5562b1c0dd47ba239ce7ef2d08d8c5f94'

def replace(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)

replace('/$scope-$role.XXXXXX','/g5-gather-graph.XXXXXX')
replace('$PWD/g2_graph_observer.py:/tmp/g2_graph_observer.py:ro','$PWD/graph_soak_observer.py:/tmp/g2_graph_observer.py:ro')
replace('if [[ $scope == soak ]];then "${docker[@]}" inspect','if [[ $scope == graph-g2 ]];then "${docker[@]}" inspect')
replace('python3 g2_graph_window.py "$out" "$dataset/mixed-domain-1024.json"','''python3 run_w8_soak.py "$dataset" "$out"
read -r since until < <(python3 -c 'import json,sys;from datetime import datetime,timezone;v=json.load(open(sys.argv[1]));print(*[datetime.fromtimestamp(v[k],timezone.utc).isoformat() for k in ("start","end")])' "$out/soak-window.json")
"${docker[@]}" logs --since "$since" --until "$until" "$name" > "$out/stability-window.log" 2>&1''');out.write_text(s)
