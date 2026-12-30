"""Rebuild one role and its parents from the verified local stock image. No network or devices required."""
import argparse,hashlib,json,subprocess
from pathlib import Path


def main(role,verify_only):
    root=Path(__file__).resolve().parent
    for line in (root/'files.sha256').read_text().splitlines():
        sha,rel=line.split('  ',1);assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==sha,rel
    cfg=json.loads((root/'manifest.json').read_bytes());builds={r['role']:r for r in cfg['builds']}
    if role not in builds:raise ValueError(f'Select one of {list(builds)}')
    if verify_only:return
    built={'stock':cfg['stock']};assert subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',cfg['stock']],text=True).strip()==cfg['stock']
    for key in chain(role,builds):
        r=builds[key];cmd=['docker','build','--pull=false','--network=none','--build-arg','BASE_IMAGE='+built[r['parent']]]
        if r['source']:cmd+=['--build-arg','SOURCE_SHA='+r['source']]
        tag='strata-rebuilt/'+key.lower()+':v2';subprocess.run(cmd+['--tag',tag,str(root/'contexts'/key)],check=True);built[key]=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',tag],text=True).strip();print(f'{key}: rebuilt {built[key]}, measured {r["image"]}',flush=True)


def chain(key,builds):
    if key!='stock':yield from chain(builds[key]['parent'],builds);yield key

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role');p.add_argument('--verify-only',action='store_true');args=p.parse_args();main(args.role,args.verify_only)
