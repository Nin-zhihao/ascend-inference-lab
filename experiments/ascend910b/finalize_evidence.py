"""生成只含本实验文件哈希的证据索引，不读取生产凭据。"""
import datetime
import hashlib
import json
import pathlib

root=pathlib.Path(__file__).parent
out=root/'evidence'/'file-index.json'
records={}
for path in sorted(root.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or path==out:
        continue
    records[path.relative_to(root).as_posix()]={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
out.write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':records},indent=2),encoding='utf-8')
print(json.dumps({'files':len(records),'index':str(out)}))
