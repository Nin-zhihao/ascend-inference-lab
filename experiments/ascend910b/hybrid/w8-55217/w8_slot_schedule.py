"""Frozen per-layer W8 slot budget; this changes weight slots only, never KV budget."""
import hashlib,json
from pathlib import Path

CHECKPOINT='375cade0403985c0d95be2225cde65e6c71770734254345de1d918e9c68da038'
def read_schedule(path,digest,base_k):
    raw=Path(path).read_bytes()
    if len(raw)>16384 or hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('capacity schedule digest mismatch')
    cfg=json.loads(raw);v=cfg['slots']
    if (cfg['version'] not in (1,2) or cfg['objective']!='page_miss_rows' or cfg['fit_split']!='tune' or cfg['checkpoint_index_sha']!=CHECKPOINT or base_k!=160 or len(v)!=40 or sum(v)!=40*base_k or v.count(256)!=(4 if cfg['version']==2 else 0) or any(type(k) is not int or k not in (128,144,160,176,192,256) for k in v)):raise ValueError('invalid fixed W8 capacity plan')
    return v
