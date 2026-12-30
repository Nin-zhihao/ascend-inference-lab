"""Run the frozen RULER protocol on the dedicated ARM board."""
import argparse
import json
from pathlib import Path
import time
import uuid

from .arm import IMAGE, collect, item, read_phase, serve
from .audit import CPU
from .compare import evaluate, select_retries, resolve
from .prepare import MANIFESTS, ROOT, VERSIONS, load, sha
from .report import render


def write(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def run(folder, profile, dry=False, transport=collect, resume_gm=False):
    started = (folder/'logs/gm.jsonl').stat().st_ctime if resume_gm else time.time()
    run_id = folder.name
    if not resume_gm:
        folder.mkdir(parents=True)
    records, results, retries = [], [], []
    verdict = dict(status='INVALID')
    smoke = profile == 'smoke'

    def phase(name, groups, gms=False, memory=False):
        if not (resume_gm and name == 'gm'):
            transport(folder, name, groups, gms, memory)
        rows = read_phase(folder, name, groups, samples, gms, memory)
        records.extend(rows)
        for row in rows:
            if row['status'] != 'PASS':
                verdict['status'] = row['status']
                raise ValueError(f"{row['batch_id']} {row['sample_id']}: {row['error']}")
        return rows

    def compare_rows(rows, controls):
        for row in rows:
            key = row['sample_id']
            data = evaluate(golden[key], controls.get(key), row)
            row['first_difference'] = data['comparison']['first_difference']
            results.append({**data, **{k:row[k] for k in ('sample_id','task','path','mode','attempt','batch_id',
                            'external_kv_transfer','ssd_read_bytes','io_scope','elapsed_seconds')}})

    try:
        samples = load(MANIFESTS, profile)
        digest = sha(MANIFESTS / (profile + '.jsonl'))
        frozen = ROOT/'datasets/frozen'/(digest + '.json')
        create = not frozen.exists() or dry
        write(folder/'run.json', dict(**VERSIONS, run_id=run_id, profile=profile, manifest_sha256=digest,
              image=IMAGE, cpu_set=CPU, gm=serve(False), gms=serve(True), dry_run=dry, started=started,
              golden_source=run_id if create else str(frozen)))
        if dry:
            verdict['error'] = 'synthetic fixture; no hardware evidence'
            if transport is collect:
                from .fixture import simulate
                transport = simulate
        serial = [x for x in samples.values() if x['mode']=='serial']
        concurrent = [item(run_id,x,'candidate',mode='concurrent') for x in samples.values() if x['mode']=='concurrent']
        gm = [[item(run_id,x,'golden')] for x in samples.values()] if create else []
        gm += [[item(run_id,x,'control')] for x in serial]
        baseline = phase('gm',gm)
        controls = {r['sample_id']:r for r in baseline if r['role']=='control'}
        if create:
            golden = {r['sample_id']:r for r in baseline if r['role']=='golden'}
            if not dry:
                frozen.parent.mkdir(parents=True,exist_ok=True)
                write(frozen,golden)
                write(frozen.with_suffix('.sha256'),sha(frozen))
        else:
            if sha(frozen) != json.loads(frozen.with_suffix('.sha256').read_text()):
                raise ValueError('golden digest mismatch')
            golden = json.loads(frozen.read_text(encoding='utf8'))
            if golden.keys()!=samples.keys() or any(r['role']!='golden' or r['status']!='PASS' for r in golden.values()):
                raise ValueError('golden coverage')
        groups = ([concurrent] if concurrent else []) + [[item(run_id,x,'candidate')] for x in serial]
        compare_rows(phase('gms',groups,True,smoke),controls)
        originals = results[:]
        retries = select_retries(results) if not smoke else []
        if retries:
            targets = [samples[k] for k in retries]
            repeat = phase('repeat-gm',[[item(run_id,x,'control',1)] for x in targets])
            replay = [item(run_id,x,'candidate',1,'concurrent') for x in targets]
            if len(replay)==1:
                replay.append(item(run_id,targets[0],'candidate',2,'concurrent'))
            groups = [[item(run_id,x,'candidate',1)] for x in targets] + [replay]
            compare_rows(phase('repeat-gms',groups,True),{r['sample_id']:r for r in repeat})
            for r in originals:
                repeats = [v for v in results if v['attempt'] and v['sample_id']==r['sample_id']]
                r['resolution'] = resolve(r,repeats)
        states = {r.get('resolution',r['status']) for r in originals}
        if states and not dry:
            verdict['status'] = 'FAIL' if 'FAIL' in states else 'PASS' if states=={'PASS'} else 'WARN'
    except Exception as exc:
        verdict['error'] = repr(exc)
        raise
    finally:
        verdict.update(retry_sample_ids=retries,elapsed_seconds=time.time()-started)
        with (folder/'samples.jsonl').open('x',encoding='utf8') as out:
            for record in records:
                print(json.dumps(record),file=out)
        write(folder/'metrics.json',results)
        write(folder/'verdict.json',verdict)
        render(folder)
        print(verdict,flush=True)
    return verdict


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--profile', required=True, choices=['smoke','lite'])
    p.add_argument('--output',type=Path,default=ROOT.parent/'accuracy-results'/('ruler-v2-'+uuid.uuid4().hex[:12]))
    p.add_argument('--dry-run',action='store_true')
    args = p.parse_args()
    print(args.output.resolve(),flush=True)
    result = run(args.output,args.profile,args.dry_run)
    raise SystemExit(int(not args.dry_run and result['status'] in ('FAIL','INVALID')))
