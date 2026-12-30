"""Instrument admission decisions in the exact B0 scheduler without changing its decisions."""
import ast, hashlib, sys
from pathlib import Path

p=Path(sys.argv[1]); raw=p.read_bytes(); assert hashlib.sha256(raw).hexdigest()=='8741d4d86eb49927b2bfaba7f7338075b62ebd71db19d4b3f1db34eb3c5c2d64'
s=raw.decode(); lines=s.splitlines(keepends=True);fn=next(n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name=='_get_new_batch_prefill_raw');patches=[]
for node in ast.walk(fn):
    if isinstance(node,ast.Assign) and any(ast.unparse(t)=='running_batch.batch_is_full' for t in node.targets) and isinstance(node.value,ast.Constant) and node.value.value is True:
        patches.append((node.lineno, f'full_guard_{node.lineno}'))
    if isinstance(node,ast.If) and ast.unparse(node.test)=='res != AddReqResult.CONTINUE':
        patches.append((node.body[0].lineno, 'adder_result'))
assert len(patches)==5
# Capture the early-return branches that bypass all five full/adder guards.
for node in ast.walk(fn):
    if not isinstance(node,ast.If) or not isinstance(node.body[0],ast.Return):
        continue
    test=ast.unparse(node.test)
    if 'running_batch.batch_is_full or len(self.waiting_queue) == 0' in test:
        patches.append((node.body[0].lineno,'already_full'))
    elif 'self.min_free_slots_delayer.should_delay' in test:
        patches.append((node.body[0].lineno,'min_free_slots_delayer'))
assert len(patches)==7
for lineno,reason in sorted(patches,reverse=True):
    i=lineno-1; indent=lines[i][:len(lines[i])-len(lines[i].lstrip())]; lines[i:i]=[indent+'from strata_admission import log_decision\n',indent+f'log_decision(self,running_batch,{reason!r},locals().get("adder"),locals().get("res"))\n']
p.write_text(''.join(lines))
