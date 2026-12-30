"""Independently recompute the three capacity control runs from archived service data."""

import collections
import hashlib
import json
import math
import re
import statistics
import sys
import tarfile
from pathlib import Path

from audit_g4_capacity import runtime_pools


def audit(root):
    archive = root / 'anchors.tar.gz'
    rows = {}
    executions = set()
    identities = set()
    with tarfile.open(archive) as src:
        def read(name):
            return src.extractfile(name).read()

        for run in read(root.name + '/anchors').decode().splitlines():
            cell = run + '/cells/8192-1024-c4/'
            cfg = json.loads(read(run+'/container.json'))[0]
            summary = json.loads(read(cell+'cell.json'))
            req = [json.loads(row) for row in read(cell+'requests.jsonl').splitlines()]
            assert len(req) == 30 and all(r['ok'] and r['received'] == 1024 for r in req)
            assert len({r['seq'] for r in req}) == 30
            assert cfg['Id'] == summary['container'] and not cfg['State']['OOMKilled']
            executions.add(cfg['Id'])
            identities.add((cfg['Image'], summary['population_sha'], summary['client_sha']))
            counts = collections.Counter(re.findall(r'Decode batch, #running-req: (\d+),', read(cell+'server-window.log').decode()))
            assert dict(counts) == summary['actual'] and counts['4'] and not summary['retractions_observed']
            for k, value in summary['p95'].items():
                assert math.isclose(statistics.quantiles([r[k] for r in req],n=100, method='inclusive')[94], value)
            pools = runtime_pools(read(run+'/server.log').decode())
            rows[run] = dict(p95=summary['p95'], requests=len(req), actual_decode_rows=counts, pools=pools)
        assert len(executions) == len(rows) == 3 and len(identities) == 1
        envelope = json.loads(read(root.name+'/envelope.json'))
        assert all(1.1 * statistics.median(v['p95'][k] for v in rows.values()) == x for k,x in envelope.items())
    return dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), runs=rows,
                envelope=envelope, scope='G4 C4 full-resident calibration, before scan. Report effective pools per process.')


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
