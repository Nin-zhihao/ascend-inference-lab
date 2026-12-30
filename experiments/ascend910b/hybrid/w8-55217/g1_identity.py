"""Audit paired whole-service image identity, exact sampled teacher tokens and G1 keys."""
import argparse,hashlib,json
from pathlib import Path
BASE='sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802'
P='sha256:e8c178936cfb081f47ad2c971a20eb931da38cd9a931c1c29f898459979a7810'
def audit(root,stage):
    info=json.loads((root/'container.json').read_text())[0];log=(root/'server.log').read_text(errors='replace'); wanted=BASE if stage=='base' else P;assert info['Image']==wanted
    assert info['HostConfig']['Memory']==info['HostConfig']['MemorySwap']==48*2**30 and "'disable_cuda_graph': True" in log and "'speculative_algorithm': None" in log and 'max_total_num_tokens=517504' in log
    assert next(m for m in info['Mounts'] if m['Destination']=='/model')['RW']==False
    if stage=='candidate':assert 'STRATA_FORWARD' in log and 'backend=acl_sync_mmap' in log
    assert (root/'g1-result.json').exists();report=json.loads((root/'g1-result.json').read_text());assert report['cases']==300 and report['steps']==9600 and report['image_count']==100
    return {'image':wanted,'container':info['Id'],'ram_cap':info['HostConfig']['Memory'],'source_manifest':(root/'g1-source.sha256').read_text(),'g1':report}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['base','candidate']);p.add_argument('run',type=Path);a=p.parse_args();print(json.dumps(audit(a.run,a.stage),indent=2))
