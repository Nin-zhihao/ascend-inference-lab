"""单卡矩阵。新任务使用独立工作目录，不覆盖此前的运行记录。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from matrix_service import execute
from matrix_stats import summarize

ROOT=Path(__file__).resolve().parent
STATE=ROOT/'results'
CONFIG=ROOT/'configs/matrix.json'


def prepare():
    data=ROOT/'data'
    data.mkdir(exist_ok=True)
    if not (data/'manifest.json').exists():
        model=ROOT.parents[1]/'strata-910b-migration-20261203/models/w8-canonical'
        sp.run(['sudo','-n','docker','run','--rm','--network','none','--memory','3g','--memory-swap','3g',
                '--cpus=2','--cpuset-cpus=0-7,12-31','--user',str(os.getuid()),'--entrypoint','python3','-v',f'{ROOT}:/exp:ro','-v',f'{data}:/data',
                '-v','/usr/share/man:/manuals:ro','-v',f'{model}:/model:ro','kv-moon:prefetch','/exp/matrix_data.py','generate'],check=True)
    manifest=json.loads((data/'manifest.json').read_text())
    for k,meta in manifest.items():
        path=data/f'{k}k.jsonl'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
        keys=set()
        for line in path.read_text().splitlines():
            item=json.loads(line);keys.add(item['key'])
            assert len(item['prefix'])==int(k)*1024-256 and len(item['question'])==128
        assert len(keys)==meta['count']
    print('已校验输入',len(manifest),sum(v['count'] for v in manifest.values()),flush=True)


def results():
    return {f.stem:json.loads(f.read_text(encoding='utf8')) for f in STATE.glob('*.json')}


def refkey(row):
    return tuple(row[k] for k in ['tokens','sessions','groups','offset','kv_mib','round'])


def run(cell):
    done=results();name=cell['id']
    if name in done:return done[name]
    if cell['scenario']!='S1':
        ref=next((r for r in done.values() if r['arm']=='GM' and r['scenario']!='S1' and refkey(r)==refkey(cell) and not r['errors']),None)
        if ref:cell['reference']=ref['run']
        elif cell['arm']!='GM':
            freeze=dict(cell,id='freeze-'+name,arm='GM',stage='freeze',check=False)
            cell['reference']=run(freeze)['run']
    cell['check']=bool(cell.get('check') and cell['arm']=='GMS')
    cell['data_sha']=json.loads((ROOT/'data/manifest.json').read_text())[str(cell['tokens']//1024)]['sha256']
    out=execute(cell,ROOT)
    r=summarize(out)
    print(name, r['ttft'],r['throughput'],r['external_kv_transfer'],r['target_seen'],r['errors'],flush=True)
    (out/'result.json').write_text(json.dumps(r,indent=2))
    if not r.get('performance_valid',True) or r['errors'] or r['swap'] or not r['acl'] or r['write_errors']:
        raise RuntimeError(f'{out.name} 检索、交换区、图或缓存读写检查未通过')
    tmp=STATE/(name+'.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(STATE/(name+'.json'))
    return r


def schedule(cells, stage, selected):
    STATE.mkdir(exist_ok=True)
    for cell in cells:
        if selected and cell['id']!=selected:continue
        if not selected and stage not in ('all',cell['stage']):continue
        if not selected and stage=='all':
            done=list(results().values())
            e1=[x for x in done if x['stage']=='E1' and x['arm']=='GMS']
            if cell['stage']=='overflow' and not (e1 and all(x['local_cache_hit']>=x['sessions']*((x['tokens']-256)//1152)*1152 for x in e1)):continue
            if cell['stage']=='E5' and cell['tokens']!=32768:
                pair={x['arm']:x for x in done if x['stage']=='E3' and x['tokens']==cell['tokens'] and x['follow']==cell['follow']}
                if not (len(pair)==2 and all(x['target_seen'] for x in pair.values()) and pair['GMS']['external_kv_transfer'] and pair['GMS']['e2e']<pair['GM']['e2e']):continue
            if cell['stage'] in ('short','prefetch'):
                pair={x['arm']:x for x in done if x['stage']=='E1' and x['follow']==8}
                a,b=pair['GM'],pair['GMS']
                if cell['stage']=='short' and not (b['ttft']<a['ttft'] and b['tpot']>a['tpot'] and b['e2e']>=a['e2e']):continue
                if cell['stage']=='prefetch' and not (b['read_mib'] and b['offload_rpc_ms'] and b['waiting_peak'] and b['queue_ms']>a['queue_ms']):continue
            if cell['stage']=='E4' and cell['tokens']==131072:
                lengths={x['tokens'] for x in done if x['stage']=='E2'}
                valid=[size for size in lengths if sum(x['target_seen'] for x in done if x['stage']=='E2' and x['tokens']==size)==2]
                if not valid or max(valid)<=8192:continue
                cell=dict(cell,tokens=max(valid),id=cell['id'].replace('128k',f'{max(valid)//1024}k'))
        if (ROOT/'pause').exists():return
        r=run(cell)
        if cell['stage']=='smoke' and not r['target_seen']:raise RuntimeError('八路并发未确认')


def main():
    p=argparse.ArgumentParser();p.add_argument('cmd',choices=['prepare','run','summarize','report'])
    p.add_argument('--stage',default='all');p.add_argument('--cell');p.add_argument('--kv-gib',type=int,choices=[12,13,14],default=14)
    args=p.parse_args();cells=json.loads(CONFIG.read_text())
    for c in cells:c['kv_mib']=args.kv_gib*1024
    if args.cmd=='prepare':prepare()
    elif args.cmd=='run':
        if args.cell and args.cell not in {c['id'] for c in cells}:p.error('未知单元')
        if args.stage not in {'all'}|{c['stage'] for c in cells}:p.error('未知阶段')
        if any(r['kv_mib']!=args.kv_gib*1024 for r in results().values()):p.error('请独立保存不同缓存预算的结果')
        schedule(cells,args.stage,args.cell)
    elif args.cmd=='summarize':
        for out in sorted((ROOT/'evidence').glob('*/after.txt')):
            if (out.parent/'result.json').exists():print(json.dumps(summarize(out.parent),ensure_ascii=False))
    else:
        from matrix_report import export
        export(list(results().values()),ROOT)


if __name__=='__main__':main()
