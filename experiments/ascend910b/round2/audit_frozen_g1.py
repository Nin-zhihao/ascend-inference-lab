"""Audit the frozen G1 corpus for a named, isolated round-two run."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_g1 import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('prefix')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if not args.prefix.replace('-', '').isalnum() or not args.prefix.endswith('-'):
        parser.error('prefix must be alphanumeric with a trailing dash')
    root = args.evidence.resolve()
    with tempfile.TemporaryDirectory(prefix='strata-g1-index-') as directory:
        indexed = Path(directory)
        frozen = root / 'g1-frozen.json'
        (indexed / frozen.name).write_bytes(frozen.read_bytes())
        for tag in ('b0', 'candidate'):
            prefix = f'e3-logits-g1-{tag}-'
            for sample in root.glob(prefix + args.prefix + '*'):
                name = sample.name[len(prefix + args.prefix):]
                target = indexed / (prefix + name)
                target.mkdir()
                for entry in ('observed.json', 'sample.json'):
                    if (sample / entry).is_file():
                        (target / entry).write_bytes((sample / entry).read_bytes())
        result = audit(indexed)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(result['status'], result['successful_pairs'], result['logit_steps'])
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
