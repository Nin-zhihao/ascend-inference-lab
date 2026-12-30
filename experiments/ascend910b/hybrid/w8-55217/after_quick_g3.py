"""Wait for the designated single-card run, then gate the formal P series on measured primaries."""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys


def decision(data):
    rows=[r for r in data['cells'] if (r['input'],r['output'],r['concurrency']) in {(n,1024,c) for n in (8192,16384) for c in (8,16)}]
    assert len(rows)==len({(r['input'],r['concurrency']) for r in rows})==4
    for r in rows:
        assert r['requests']==max(30,5*r['concurrency']) and r['base']['committed_tok_s']>0 and r['candidate']['committed_tok_s']>0
    # Same stage-admission rule as run_g3_eager.sh. Formal acceptance is stricter.
    return dict(start_formal=any(r['ratio']['committed_tok_s']>1 for r in rows),primary_cells=rows,interpretation='Quick stage transition only. If all four are slower, keep evidence for capacity analysis; do not mark G3 passed or formally measured.')


def main(pid):
    q=Path('service-qualification.WXjO1w');assert q.is_dir();fd=os.pidfd_open(pid)
    argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert argv[1:3]==[b'continue_remaining_screen.sh',b'1057699']
    poll=select.poll();poll.register(fd,select.POLLIN);poll.poll();os.close(fd)
    run=Path((q/'remaining-screen.started').read_text().strip());assert run.name.startswith('remaining-screen.') and (run/'exit').read_text().strip()=='0'
    data=(q/'screen-result.json').read_bytes();assert data==(run/'report.json').read_bytes();result=decision(json.loads(data));result.update(quick_run=str(run))
    with (q/'formal-admission.json').open('x') as out:json.dump(result,out,indent=2)
    if result['start_formal']:
        done=subprocess.run(['bash','run_g3_eager.sh','g1-candidate.3hVkQW',str(q)],check=False)
        (q/'formal-g3.exit').write_text(str(done.returncode)+'\n');return done.returncode
    return 0

if __name__=='__main__':sys.exit(main(int(sys.argv[1])))
