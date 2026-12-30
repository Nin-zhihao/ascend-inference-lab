"""Audit v0.30 service cells directly from client token events and runtime records."""
import json
import math
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def audit(root):
    pair = root / 'g6-inspect-pair.fwHJey'
    assert (pair / 'selected').read_text().strip() == 'stock'
    output, populations = {}, {}
    for line in (pair / 'service-order').read_text().splitlines():
        mode, arm, rc = line.split()
        arm = root / arm
        container = read(arm / 'container.json')[0]
        assert container['Image'] == 'sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b'
        assert container['HostConfig']['Memory'] == container['HostConfig']['MemorySwap'] == 48 * 2**30
        assert not container['State']['OOMKilled'] and not container['State']['Running']
        if mode == 'graph-mtp':
            log = (arm / 'server.log').read_text(errors='replace')
            assert rc == '1' and all(x in log for x in ('spec_sequence_indices_cpu', 'aclrtMallocHostWithCfg', '207001', 'EL0004'))
            output[mode] = {'status': 'failed before serving', 'failure': 'GDN builder CPU pinned allocation'}
            continue
        assert rc == '0' and mode in ('graph-only', 'eager')
        output[mode] = {}
        for c in (4, 8, 16):
            folder = arm / f'c{c}'
            summary = read(folder / 'summary.json')
            population = read(folder / 'inputs.json')['population_sha']
            assert populations.setdefault(c, population) == population
            rows = [json.loads(l) for l in (folder / 'requests.jsonl').read_bytes().splitlines()]
            assert sorted(r['seq'] for r in rows) == list(range(max(30, 5*c)))
            assert all(r['ok'] and r['received'] == sum(n for _, n in r['events']) == 128 for r in rows)
            rate = len(rows)*128 / (max(r['end'] for r in rows) - min(r['start'] for r in rows))
            assert math.isclose(rate, summary['committed_tok_s']) and summary['peak_running'] == c
            if mode == 'graph-only':
                assert any(b['raw'] == b['padded'] == c and b['dispatch'] == 'FULL' and b['count'] > 0 for b in summary['target_dispatch_buckets'])
            output[mode][c] = dict(committed_tok_s=rate, p95=summary['p95'], requests=len(rows), population_sha=population)
    assert set(output) == {'eager', 'graph-only', 'graph-mtp'}
    return output


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
