"""Collect eight pre-selected routed-layer traces using the live isolated server."""
import json
import pathlib
import subprocess
import sys
import urllib.request

mode=sys.argv[1]
assert mode in ('b0','candidate')
root=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
log=root/'evidence'/('g1-'+mode+'-trace.log')
assert not log.exists()
assert urllib.request.urlopen('http://127.0.0.1:18081/health',timeout=5).status==200
cmd='exec python3 /experiment/g1_suite.py '+mode+' --prefix trace- --only-layer-traces > /experiment/evidence/g1-'+mode+'-trace.log 2>&1'
subprocess.run(['sudo','-n','docker','exec','-d','strata-910b-e0-20261116','bash','-lc',cmd],check=True)
print(json.dumps({'started':mode,'log':str(log)}))
