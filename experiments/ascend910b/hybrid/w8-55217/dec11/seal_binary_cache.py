"""Hash the device binaries and their precise write times in one isolated Triton cache."""
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);v={str(f.relative_to(p)):dict(sha=hashlib.sha256(f.read_bytes()).hexdigest(),mtime_ns=f.stat().st_mtime_ns) for f in sorted(p.rglob('*.npubin'))};assert v;print(json.dumps(v,sort_keys=True))
