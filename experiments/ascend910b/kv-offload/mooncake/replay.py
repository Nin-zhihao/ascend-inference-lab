"""由实测的单组配置启动，参数二可指向新基线的目录名。"""
import argparse,json,os,subprocess,sys
from pathlib import Path

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('arm',choices=['E1','E2','E3','P0','P1'])
parser.add_argument('--ref')
parser.add_argument('--output',type=int,default=128,choices=[128,1024])
args=parser.parse_args()
cfg=json.loads((root/'configs'/f'{args.arm}.json').read_text())
ref=args.ref or cfg['reference']
if ref=='self':
    if args.arm!='E1' or args.output!=128:parser.error('仅 128 token 原生组可创建基线，请指定 --ref')
elif Path(ref).name!=ref or not (root/'evidence'/ref/'128/requests.jsonl').is_file():
    parser.error('需要已完成的原生 128 token 基线目录名')
env=os.environ.copy()
for key in ['POOL_GIB','LOCAL_MIB','SSD_MIB','COLD_FILES','LEASE_MS','FAST_FLUSH','CHECK_ONLY','FRESH_CHECK','TRACE_KEYS','KV_MIB']:
    env.pop(key,None)
env.update(cfg['environment'])
subprocess.run([sys.executable,'measure.py',args.arm,ref,str(args.output)],cwd=root,check=True,env=env)
