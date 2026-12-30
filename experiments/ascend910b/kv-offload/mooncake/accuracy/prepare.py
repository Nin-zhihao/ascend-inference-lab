"""Run pinned RULER generators with the exact deployed tokenizer."""
import argparse
import json
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .scoring import REF, REV, ROOT, SCRIPTS, TASKS, sha

TOKENIZER = REF / 'qwen36-arm-tokenizer.json'
INPUTS = {'hotpotqa': ('hotpotqa-mirror.json', 'e3da074df24e8369009918aa5cdbdd254dadcde4c63f7569d36afd6f2268caa8'),
          'english_words': ('english_words.json', 'affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca')}
MANIFESTS = ROOT / 'datasets/manifests/ruler-v2'
SERIAL = {'16384-vt-3', '16384-qa_2-3', '65536-cwe-2', '65536-vt-3'}
VERSIONS = dict(dataset_version=REV, model_revision='93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99',
                tokenizer_revision='5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42',
                weights_revision='cbff55d203f3ade8d63b2839cc42557252fc35f5b0517159f62a1a71fabb8f03')


VERSIONS.update(protocol='ruler-v2', words_sha256=INPUTS['english_words'][1], hotpot_sha256=INPUTS['hotpotqa'][1])


def mode_for(profile, key):
    return 'serial' if profile == 'smoke' or key in SERIAL else 'concurrent'


def layout(profile):
    if profile not in ('smoke', 'lite'):
        raise ValueError('release is reserved for L2')
    spec = json.loads((ROOT / 'profiles' / (profile + '.yaml')).read_text())
    return {f'{length}-{task}-{i}': (int(length), task, i)
            for length, tasks in spec.items() for task, count in tasks.items() for i in range(count)}


def generation(task):
    return dict(max_tokens=TASKS[task][1], seed=42, temperature=0)


def validate(profile, rows):
    spec = layout(profile)
    if [r['sample_id'] for r in rows] != list(spec):
        raise ValueError('manifest coverage mismatch')
    for r in rows:
        length, task, _ = spec[r['sample_id']]
        ids = r['prompt_token_ids']
        if (any(r.get(k) != v for k, v in VERSIONS.items()) or r['generation_config'] != generation(task)
                or r.get('mode') != mode_for(profile, r['sample_id'])
                or r['context_length'] != length or r['task'] != task or not r['reference_answers']
                or not all(isinstance(a, str) and a.strip() for a in r['reference_answers'])
                or not length * .8 <= len(ids) <= length - TASKS[task][1]
                or not all(type(t) is int and t >= 0 for t in ids)):
            raise ValueError('invalid manifest row: ' + r['sample_id'])


def load(folder, profile):
    path = folder / (profile + '.jsonl')
    if sha(path) != path.with_suffix('.sha256').read_text().strip():
        raise ValueError('manifest digest mismatch')
    rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    validate(profile, rows)
    return {r['sample_id']: r for r in rows}


def generate(profile, tmp):
    import yaml
    from tokenizers import Tokenizer
    if sha(TOKENIZER) != VERSIONS['tokenizer_revision']:
        raise ValueError('tokenizer changed')
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    src = tmp / 'synthetic'
    shutil.copytree(SCRIPTS / 'data/synthetic', src, ignore=shutil.ignore_patterns('json', '__pycache__'))
    (src / 'json').mkdir()
    for name, (file, digest) in INPUTS.items():
        if sha(REF / file) != digest:
            raise ValueError(file)
        shutil.copyfile(REF / file, src / 'json' / (name + '.json'))
    shutil.copyfile(SCRIPTS / 'data/manifest_utils.py', src / 'manifest_utils.py')
    shutil.copyfile(ROOT / 'ruler_tokenizer.py', src / 'tokenizer.py')
    local_tokenizer = tmp / 'tokenizer.json'
    shutil.copyfile(TOKENIZER, local_tokenizer)
    config = yaml.safe_load((SCRIPTS / 'synthetic.yaml').read_text(encoding='utf8'))
    base = runpy.run_path(str(src / 'constants.py'))['TASKS']
    spec = layout(profile)
    for key, (length, task, i) in spec.items():
        name, budget = TASKS[task]
        cfg = base[name]
        if config[task]['task'] != name or budget != cfg['tokens_to_generate']:
            raise ValueError(task)
        if not i:
            count = sum(x[:2] == (length, task) for x in spec.values())
            dest = tmp / str(length)
            args = dict(save_dir=dest, save_name=task, tokenizer_path=local_tokenizer, max_seq_length=length,
                        tokens_to_generate=budget, num_samples=count, random_seed=42 + length,
                        template=cfg['template'] + cfg['answer_prefix'], **config[task]['args'])
            if task == 'qa_2' and length == 65536:
                args['pre_samples'] = 4
            subprocess.run([sys.executable, '-X', 'utf8', str(src / (name + '.py')),
                            *(f'--{k}={v}' for k, v in args.items())], check=True, timeout=300)
            data = (dest / task / 'validation.jsonl').read_text(encoding='utf8').splitlines()
        item = json.loads(data[i])
        ids = tokenizer.encode(item['input'] + item.get('answer_prefix', ''), add_special_tokens=False).ids
        mode = mode_for(profile, key)
        yield dict(sample_id=key, task=task, context_length=length, mode=mode, prompt=item['input'] + item.get('answer_prefix', ''), prompt_token_ids=ids,
                   reference_answers=item['outputs'], generation_config=generation(task), **VERSIONS)


def prepare(folder, profile):
    path = folder / (profile + '.jsonl')
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            rows = list(generate(profile, Path(tmp)))
        validate(profile, rows)
        folder.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf8', newline='\n') as f:
            for row in rows:
                print(json.dumps(row, separators=(',', ':')), file=f)
        with path.with_suffix('.sha256').open('x') as f:
            print(sha(path), file=f)
    print(path, len(load(folder, profile)), sha(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', required=True, choices=['smoke', 'lite'])
    parser.add_argument('--output', type=Path, default=MANIFESTS)
    args = parser.parse_args()
    prepare(args.output, args.profile)
