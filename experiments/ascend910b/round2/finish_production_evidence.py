"""Finish the production evidence after a transport loss during recovery."""
import sys
from pathlib import Path

from run_w4_gate_remote import EVIDENCE, ready, read, save, verify_prod


out = Path(sys.argv[1])
before = read(out / 'production-before.json')
if not (out / 'production-restored.json').exists():
    ready(18080, 180)
    old = read(EVIDENCE / 'production-before-restart-verify.json')['status']
    status = verify_prod(old, before['status']['id'], restored=True)
    assert status['status'] == before['status'] and status['health'] == 200
    save(out / 'production-restored.json', status)
