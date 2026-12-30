"""Freeze eager screen candidates and protocol before any formal measurement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from audit_slot_screen import audit, read
from freeze_formal_inputs import CONCURRENCIES, LENGTHS


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


def select(results, quant):
    stock = results[f'{quant}-stock']
    assert stock['passed']
    eligible = []
    choices = {}
    for label, row in results.items():
        if not label.startswith(quant) or label.endswith('-stock'):
            continue
        if not row['passed']:
            choices[label] = {'disposition': 'launch or workload failure'}
            continue
        ready_reduction = stock['hbm_after_ready_mib'] - row['hbm_after_ready_mib']
        ratios = [row['cells'][f'c{n}-{profile}']['output_tokens_s'] /
                  stock['cells'][f'c{n}-{profile}']['output_tokens_s']
                  for n in (8, 16) for profile in ('cold', 'hot')]
        minimum = min(ratios)
        choices[label] = dict(ready_reduction_mib=ready_reduction, min_c8_c16_ratio=minimum,
                              ratios=ratios, screen_headroom_ge_8gib=ready_reduction >= 8192,
                              disposition='considered')
        eligible.append((ready_reduction >= 8192, minimum, ready_reduction, label))
    if not eligible:
        return dict(selected=None, choices=choices)
    label = max(eligible)[3]
    for item, row in choices.items():
        if row['disposition'] == 'considered':
            if item == label:
                row['disposition'] = 'selected'
            elif row['screen_headroom_ge_8gib'] != choices[label]['screen_headroom_ge_8gib']:
                row['disposition'] = 'less HBM headroom in screen'
            else:
                row['disposition'] = 'lower minimum large-batch throughput ratio'
    return dict(selected=label, choices=choices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('screen', type=Path)
    p.add_argument('formal_inputs', type=Path)
    p.add_argument('g1_contract', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    data = audit(args.screen)
    results = data['results']
    assert set(results) == {'w4-stock','w4-64','w4-96','w4-112','w4-128','w4-192','w8-stock','w8-64','w8-128','w8-192'}
    formal = read(args.formal_inputs / 'manifest.json')
    assert {(c['concurrency'], c['input_tokens']) for c in formal['cells']} == {(n,l) for n in CONCURRENCIES for l in LENGTHS}
    assert len(formal['cells']) == 30 and formal['rounds'] == 3
    for name, desc in formal['files'].items():
        assert hash_file(args.formal_inputs / name) == desc['sha256']
    args.output.mkdir()
    selections = {quant: select(results, quant) for quant in ('w4','w8')}
    for quant, selection in selections.items():
        candidate = selection['selected']
        if candidate:
            source = args.screen / candidate / 'launch.json'
            dest = args.output / f'{quant}-eager-candidate.json'
            dest.write_bytes(source.read_bytes())
            selection['candidate_sha256'] = hash_file(dest)
    write(args.output / 'screen-audit.json', data)
    write(args.output / 'freeze.json', dict(
        screen_attempt=args.screen.name,
        selections=selections,
        decision='prefer at least 8 GiB of ready HBM headroom, then maximize the minimum cold/hot C8/C16 throughput ratio against paired stock',
        formal_g2_measured=False,
        matrix_manifest_sha256=hash_file(args.formal_inputs / 'manifest.json'),
        checkpoint_manifest_sha256=hash_file(args.screen / 'checkpoints.json'),
        g1_contract_sha256=hash_file(args.g1_contract),
        scope={'primary_joint': 'w4', 'secondary_quantization': 'w8',
               'slot_freeze': 'both branches', 'joint_parameters': 'pending task 5'},
        formal_matrix=formal,
    ))


if __name__ == '__main__':
    main()
