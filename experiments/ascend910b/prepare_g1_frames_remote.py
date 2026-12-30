"""Copy and hash only the selected historical images into the experiment bind mount."""
import hashlib
import json
import pathlib
import shutil

source=pathlib.Path('/home/armuser/qwen-matrix-20261027/unique-frames')
dest=pathlib.Path('/home/armuser/strata-910b-poc-20261116/g1-frames')
dest.mkdir(exist_ok=True)
records={}
for path in sorted(source.glob('frame-*.jpg'))[:100]:
    target=dest/path.name
    original=hashlib.sha256(path.read_bytes()).hexdigest()
    if target.exists():assert hashlib.sha256(target.read_bytes()).hexdigest()==original
    else:shutil.copy2(str(path),str(target))
    records[path.name]=original
assert len(records)==len(set(records.values()))==100
(dest.parent/'evidence/g1-frame-sources.json').write_text(json.dumps({'source':str(source),'sha256':records},indent=2))
print('100 unique image sources copied and verified')
