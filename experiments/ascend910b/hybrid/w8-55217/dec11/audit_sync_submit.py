"""Account for nonoverlapping ACL host calls in one frozen transfer trace."""
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path


def audit(root):
    trace = (root/'acl_sync.trace.json').read_bytes()
    experiment = json.loads((root/'result.json').read_bytes())
    sha = hashlib.sha256(trace).hexdigest()
    assert sha == experiment['results']['acl_sync']['trace_sha']
    ev = json.loads(trace, parse_float=Decimal)
    ev = ev if isinstance(ev, list) else ev['traceEvents']
    marker, = [e for e in ev if e.get('ph')=='X' and e['name']=='acl_sync_submit_rows']
    start = Decimal(marker['ts']); duration = Decimal(marker['dur']); end = start+duration
    pid, = [e['pid'] for e in ev if e['name']=='process_name' and e['args']['name']=='CANN']
    spans = sorted((Decimal(e['ts']),Decimal(e['dur']),e['name']) for e in ev if e.get('ph')=='X' and e['pid']==pid and start<=Decimal(e['ts'])<end)
    assert spans and all(a+d<=b for (a,d,_),(b,_,_) in zip(spans,spans[1:])) and spans[-1][0]+spans[-1][1]<=end
    widths = experiment['field_bytes']; experts=experiment['experts']; expected=['AscendCL@aclrtSynchronizeStreamWithTimeout','AscendCL@aclrtMemcpy']*(len(experts)*len(widths))
    assert [s[2] for s in spans]==expected and len(expected)==228
    copy=[s[1] for s in spans[1::2]]; sync=sum(s[1] for s in spans[::2]); total=sum(copy)
    return dict(trace_sha256=sha,fixture=experiment['fixture_sha'],payload_bytes=experiment['submitted_payload_bytes'],marker_us=float(duration),copies=len(copy),copy_api_us=float(total),stream_sync_us=float(sync),outside_the_two_apis_us=float(duration-total-sync),per_field=[{'row_bytes':w,'host_copy_api_us':float(sum(copy[i::len(widths)]))} for i,w in enumerate(widths)],scope='Single profiled submission; exclusive host intervals, not hardware DMA duration or 100-run medians.')


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
