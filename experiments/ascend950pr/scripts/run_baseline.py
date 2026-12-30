import argparse
import datetime as dt
import json
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

from monitor import BASE, CFG, DOCKER, sample, snapshot
from analyze import report, valid, repeats


def matrix():
    jobs = {}
    for i, k in enumerate(CFG['inputs_k']):
        for c in CFG['concurrency']:
            key = f'{chr(65+i)}{c:02}'
            jobs[key] = dict(length=k*1024, c=c, n=max(8,3*c), output=CFG['output'],
                             seed=CFG['seed']+10000*len(jobs), url=CFG['url'], model=CFG['model'])
    return jobs


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf8')
    tmp.replace(path)


def check(s, origin, sent):
    if s['num_preemptions_total'] != origin['num_preemptions_total']:
        raise RuntimeError('Preemption or counter reset')
    count = s['request_success_total'] - origin['request_success_total']
    active = s['num_requests_waiting'] + s['num_requests_running']
    if count < 0 or count + active > sent:
        raise RuntimeError('Unexpected traffic or counter reset')
    return active == 0 and count == sent


def trial(folder, name, job, meta, deadline):
    identity = meta['frozen']['identity']
    origin = meta['initial']
    lines = queue.Queue()
    sent = len_results = 0
    passed = True
    started = done = ready = False
    before = time.monotonic()
    with (folder/'monitoring'/f'{name}.jsonl').open('x') as monitor, \
         (folder/'raw'/f'{name}.jsonl').open('x') as raw, \
         (folder/'logs'/f'{name}.log').open('x') as log:
        def tick():
            if time.time() >= deadline:
                raise RuntimeError('Exclusive window expired')
            s = sample(identity)
            print(json.dumps(s),file=monitor,flush=True)
            return s

        check(tick(),origin,0)
        code = Path(__file__).with_name('worker.py').read_text(encoding='utf8')
        proc = subprocess.Popen(['docker','exec','-i',CFG['container'],'python3','-B','-u','-c',code,json.dumps(job)],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True)
        def read():
            for line in proc.stdout:
                lines.put(line)
        reader = threading.Thread(target=read,daemon=True)
        reader.start()
        try:
            while True:
                t = time.monotonic()
                s = tick()
                if proc.poll() is not None:
                    reader.join(2)
                while not lines.empty():
                    line = lines.get_nowait()
                    if not line.startswith('BENCH '):
                        print(line,file=log)
                        continue
                    event = json.loads(line[6:])
                    print(line[6:].strip(),file=raw,flush=True)
                    kind = event['kind']
                    if kind == 'ready':
                        ready = True
                    elif kind == 'start':
                        sent += 1
                    elif kind == 'result':
                        len_results += 1
                        passed &= valid(event,job)
                    elif kind == 'done':
                        done = True
                idle = check(s,origin,sent)
                if done:
                    if proc.wait(timeout=15) or sent != job['n'] or len_results != sent:
                        raise RuntimeError('Incomplete run')
                    break
                if proc.returncode is not None or (not ready and t-before > 180):
                    raise RuntimeError('Worker failed: '+name)
                if ready and t-before >= 10 and proc.poll() is None:
                    if not started and not idle:
                        raise RuntimeError('Not idle')
                    started = True
                    proc.stdin.write('go\n')
                    proc.stdin.flush()
                time.sleep(max(0,1-time.monotonic()+t))
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)
            reader.join(2)
            proc.stdout.close()
        for _ in range(300):
            if idle:
                meta['initial'] = s
                return passed
            time.sleep(1)
            s = tick()
            idle = check(s,origin,sent)
        raise RuntimeError('Queue or counters not settled')


def select(args,jobs):
    if args.case:
        return [args.case]
    if args.stage == 'smoke':
        return CFG['smoke']
    if args.stage:
        letters = dict(short='ABCD',medium='EF',long='GH')[args.stage]
        return [k for k in jobs if k[0] in letters]
    return list(dict.fromkeys(CFG['smoke']+list(jobs)))


def main():
    jobs = matrix()
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--case',choices=jobs)
    group.add_argument('--stage',choices=['short','medium','long','smoke'])
    group.add_argument('--all',action='store_true')
    group.add_argument('--retest',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume')
    parser.add_argument('--exclusive-until',help='ISO 8601 with UTC offset')
    a = parser.parse_args()
    order = select(a,jobs)
    if a.dry_run:
        print(json.dumps(dict(cases={k:jobs[k] for k in order},count=len(order),requests=sum(jobs[k]['n'] for k in order)),indent=2))
        return
    if not a.exclusive_until or not (a.resume or a.all or a.stage or a.case):
        parser.error('Specify scope and confirmed --exclusive-until; retest requires --resume')
    until = dt.datetime.fromisoformat(a.exclusive_until)
    if not until.tzinfo or until.timestamp() <= time.time():
        parser.error('Expected future time with offset')
    import fcntl
    lock = (BASE/'.baseline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run = a.resume or dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    if not re.fullmatch(r'\d{8}T\d{6}Z',run):
        parser.error('Invalid run id')
    folder = BASE/'results'/run
    path = folder/'manifest.json'
    frozen = folder/'baseline_metadata.json'
    meta = snapshot()
    if a.resume:
        if json.loads(frozen.read_text())['frozen'] != json.loads(json.dumps(meta['frozen'])):
            raise RuntimeError('Environment changed: start a new run')
        records = json.loads(path.read_text())
        if not (a.all or a.case or a.stage or a.retest):
            order = records['order']
    else:
        folder.mkdir(parents=True)
        for sub in ['raw','logs','monitoring','figures']:
            (folder/sub).mkdir()
        save(frozen,meta)
        records = dict(cases={k:dict(job=v,status='PENDING') for k,v in jobs.items()})
    print('run_id:',run,flush=True)
    cases = records['cases']
    if a.retest:
        order = repeats(folder,records)
    records.update(order=order,exclusive_until=a.exclusive_until)
    save(path,records)
    warm = set()
    try:
        for key in order:
            base,_,rnd = key.partition('-r')
            job = jobs[base].copy()
            if rnd:
                job.update(n=max(100,job['n']),seed=job['seed']+int(rnd)*1000)
            row = cases.setdefault(key,dict(job=job,status='PENDING'))
            if row['status']=='PASSED':
                continue
            attempt = key+'-'+str(time.time_ns())
            row.update(status='RUNNING',file=attempt,reason='')
            save(path,records)
            print(attempt,flush=True)
            try:
                if key[0] not in warm:
                    seed = job['seed']+9000+len(row.get('attempts',[]))
                    if not trial(folder,attempt+'-warm',dict(job,c=1,n=1,seed=seed),meta,until.timestamp()):
                        raise RuntimeError('Warmup invalid')
                    warm.add(key[0])
                ok = trial(folder,attempt,job,meta,until.timestamp())
                row['status'] = 'PASSED' if ok else 'INVALID'
                if not ok:
                    raise RuntimeError('Request failure or usage/timing mismatch')
            except BaseException as error:
                if row['status']=='RUNNING':
                    row['status']='FAILED' if (folder/'raw'/f'{attempt}.jsonl').exists() else 'BLOCKED'
                row['reason']=str(error)
                raise
            finally:
                row.setdefault('attempts',[]).append({k:row[k] for k in ('file','status','reason')})
                save(path,records)
            if key in ('H01','D64','F64','H64'):
                report(folder)
    finally:
        report(folder)
        final = snapshot()
        save(folder/('postcheck-'+str(time.time_ns())+'.json'),final)
        if final['frozen'] != meta['frozen']:
            raise RuntimeError('Deployment changed')


if __name__ == '__main__':
    main()
