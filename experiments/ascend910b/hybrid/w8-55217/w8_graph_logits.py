"""Diagnostic-only post-replay capture; use the same frozen comparison/forcing as eager."""
import json
from pathlib import Path
from g1_observer import capture
_ROOT=Path('/evidence');_HOOK=capture({});_NAME=None;_STEP=0;_EXTRA_IGNORED=False

def after_runner(output,mode,replayed):
    global _NAME,_STEP,_EXTRA_IGNORED
    marker=_ROOT/'g1-active.json'
    if not marker.exists() or output.next_token_logits is None:return
    name=json.loads(marker.read_bytes())['name']
    if name!=_NAME:_NAME=name;_STEP=0;_EXTRA_IGNORED=False
    # SGLang performs one scheduler forward after producing the final requested
    # token. G1 scores the 32 token-producing forwards only; do not turn this
    # bookkeeping forward into a 33rd sample or perturb its logits.
    if _STEP==32:
        assert not _EXTRA_IGNORED and mode.is_decode(),(name,_STEP,mode,replayed)
        _EXTRA_IGNORED=True
        return
    assert _STEP<32 and ((mode.is_extend() and not replayed) or (mode.is_decode() and replayed)),(name,_STEP,mode,replayed)
    _HOOK(None,None,output)
    with (_ROOT/'g1'/name/'dispatch.jsonl').open('a') as f:f.write(json.dumps(dict(step=_STEP,mode=mode.name,replayed=replayed))+'\n')
    _STEP+=1
