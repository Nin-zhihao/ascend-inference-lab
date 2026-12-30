"""在已冻结的首轮结果上，按剩余独占预算整组安排复测。"""
import argparse
import datetime as dt
import json
import re
import statistics
import time

from analyze import groups, results, report
from monitor import BASE, snapshot
from run_baseline import save, trial


def normalized(data):
    copy=json.loads(json.dumps(data))
    copy['mounts'].sort()
    return copy


def targets(data):
    peaks, neighbours = [], []
    for group in groups(data):
        if group:
            peak=max(group,key=lambda d:d['output_tps'])
            peaks.append(peak)
            neighbours.extend(d for d in group if d['c'] in (peak['c']/2,peak['c']*2))
    # 先覆盖可完成的峰值，再按预算补相邻点。每组保留 6% 的时间余量。
    return peaks+neighbours


def main():
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',required=True)
    parser.add_argument('--exclusive-until',required=True)
    args=parser.parse_args()
    until=dt.datetime.fromisoformat(args.exclusive_until)
    if not re.fullmatch(r'\d{8}T\d{6}Z',args.resume) or not until.tzinfo or until.timestamp()<=time.time():
        parser.error('Invalid run or deadline')
    lock=(BASE/'.baseline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    folder=BASE/'results'/args.resume
    path=folder/'manifest.json'
    records=json.loads(path.read_text())
    cases=records['cases']
    original=json.loads((folder/'baseline_metadata.json').read_text())['frozen']
    meta=snapshot()
    if normalized(meta['frozen'])!=normalized(original):
        raise RuntimeError('Deployment changed')
    data=results(folder,records)
    queue=targets(data)
    records['retest_targets']=[d['case'] for d in queue]
    records['retest_deadline']=args.exclusive_until
    deadline=until.timestamp()-120
    try:
        for d in queue:
            base=d['case']
            j=cases[base]['job']
            n=max(100,j['n'])
            values=[]
            for rnd in range(1,6):
                if rnd==4 and statistics.stdev(values)/statistics.mean(values)<=.05:
                    break
                key=f'{base}-r{rnd}'
                if key in data and data[key]['status']=='PASSED':
                    values.append(data[key]['output_tps'])
                    continue
                est=1.06*(n*1024/d['output_tps']+12)
                left=(4-rnd if rnd<=3 else 6-rnd)*est+60
                if time.time()+left>deadline:
                    records.setdefault('deferred',{})[base]=dict(next_round=rnd,estimated_seconds=left)
                    print('No window:',key,round(left),flush=True)
                    save(path,records)
                    break
                job=dict(j,n=n,seed=j['seed']+1000*rnd)
                name=key+'-'+str(time.time_ns())
                row=cases.setdefault(key,dict(attempts=[]))
                row.update(status='RUNNING',job=job,file=name,reason='')
                save(path,records)
                print(name,flush=True)
                try:
                    if rnd==1 and not trial(folder,name+'-warm',dict(job,c=1,n=1,seed=j['seed']+8000),meta,deadline):
                        raise RuntimeError('Warmup invalid')
                    if not trial(folder,name,job,meta,deadline):
                        raise RuntimeError('Retest invalid')
                    row['status']='PASSED'
                    from analyze import read, summarize
                    values.append(summarize(list(read(folder/'raw'/(name+'.jsonl'))),[],job)['output_tps'])
                except BaseException as exc:
                    row.update(status='FAILED',reason=str(exc))
                    raise
                finally:
                    row['attempts'].append({k:row[k] for k in ('file','status','reason')})
                    save(path,records)
            report(folder)
    finally:
        final=snapshot()
        save(folder/f'postcheck-{time.time_ns()}.json',final)
        report(folder)
        if normalized(final['frozen'])!=normalized(original):
            raise RuntimeError('Final deployment mismatch')


if __name__=='__main__':
    main()
