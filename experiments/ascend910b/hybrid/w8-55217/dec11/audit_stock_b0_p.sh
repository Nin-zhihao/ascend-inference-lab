#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
# Model import uses the Ascend runtime, so use the same card reservation as inference.
exec 9>service-qualification.WXjO1w/v2-board.lock;flock -w 172800 9
out=$(mktemp -d w8-identity.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"
stock=b0-eager-w8-stock.lN538a;orig=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))[0]["Image"])' "$stock/container.json");[[ $orig == sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5 ]]
sudo -n docker run --rm --pull=never --network none --name "strata-$out" --memory 48g --memory-swap 48g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -e ASCEND_RT_VISIBLE_DEVICES=0 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/w8_runtime_identity.py:/probe.py:ro" --entrypoint bash "$orig" -lc 'python3 /probe.py' > "$out/stock.log" 2>&1
python3 - "$out" <<'PY'
from pathlib import Path
import json,hashlib,sys,difflib,subprocess
q=Path(sys.argv[1]); stock,base,paged=map(Path,('b0-eager-w8-stock.lN538a','g2-ordered-base.RGooXf','g2-ordered-candidate.zDpHJ6')); read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();runs={}
for role,r in [('stock',stock),('base',base),('paged',paged)]:
 c=read(r/'container.json')[0];img=read(r/'image.json')[0];assert c['Image']==img['Id'] and c['HostConfig']['Memory']==c['HostConfig']['MemorySwap']==48*2**30
 if role=='stock':
    markers=[x for x in (q/'stock.log').read_text().splitlines() if x.startswith('STRATA_IDENTITY_JSON ')];assert len(markers)==1;modules=json.loads(markers[0].split(' ',1)[1]);origin='dedicated same-image import with board attached'
 else:modules=read(r/'worker-modules.json');origin='loaded service worker modules'
 runs[role]=dict(run=str(r),image=c['Image'],digests=img.get('RepoDigests'),cmd=c['Config']['Cmd'],env=[e for e in c['Config']['Env'] if e.startswith('STRATA_')],module_origin=origin,modules=modules,backend='acl_sync_mmap' if role=='paged' else 'resident native W8',read_only_model=next(m['Source'] for m in c['Mounts'] if m['Destination']=='/model' and not m['RW']))
gdn='sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent_decode_optimized';m='sglang.srt.hardware_backend.npu.moe.w8_paged_layer';assert runs['stock']['modules'][m] is None and runs['base']['modules'][m] is None and runs['paged']['modules'][m] is not None
assert len(set(r['read_only_model'] for r in runs.values()))==1 and runs['stock']['modules'][gdn]['sha256']!=runs['base']['modules'][gdn]['sha256']==runs['paged']['modules'][gdn]['sha256'];assert 'backend=acl_sync_mmap' in (paged/'server.log').read_text();path=runs['stock']['modules'][gdn]['origin'];cid=(stock/'container.txt').read_text().strip();subprocess.run(['sudo','-n','docker','cp',cid+':'+path,str(q/'stock-gdn.py')],check=True);patched=Path('rollback-rebuild.fAjT8L/context/fused_sigmoid_gating_recurrent_decode_optimized_patched.py');assert sha(q/'stock-gdn.py')==runs['stock']['modules'][gdn]['sha256'] and sha(patched)==runs['base']['modules'][gdn]['sha256'];diff=''.join(difflib.unified_diff((q/'stock-gdn.py').read_text().splitlines(True),patched.read_text().splitlines(True),fromfile='stock/gdn.py',tofile='b0/gdn.py'));(q/'statefix.diff').write_text(diff)
(q/'manifest.json').write_text(json.dumps(dict(runs=runs,checkout='8993f790be4cb25a955d90c9cde6882d2dcddb99',statefix_patch_sha=sha(q/'statefix.diff'),paged_source=Path('p-eager-build.HEwt1n/source').read_text().strip(),paged_file_seal_sha=sha(Path('p-eager-build.HEwt1n/sha256'))),indent=2))
PY
npu-smi info > "$out/after"
