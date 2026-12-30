"""Start one bounded G1 phase, retain PID/log and never overwrite an earlier run."""
import json
import pathlib
import shlex
import subprocess
import sys
import urllib.request

mode=sys.argv[1]
assert mode in ('b0','candidate')
root=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
log=root/'evidence'/('g1-'+mode+'-suite.log')
assert not log.exists()
assert urllib.request.urlopen('http://127.0.0.1:18081/health',timeout=5).status==200
cmd='exec python3 /experiment/g1_suite.py '+shlex.quote(mode)+' > /experiment/evidence/g1-'+mode+'-suite.log 2>&1'
subprocess.run(['sudo','-n','docker','exec','-d','strata-910b-e0-20261116','bash','-lc',cmd],check=True)
print(json.dumps({'started':mode,'log':str(log)}))
