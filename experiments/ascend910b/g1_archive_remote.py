"""Archive G1 metrics/metadata without duplicating the archived raw tensors."""
import hashlib
import json
import pathlib
import tarfile

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116/evidence')
manifest={}
archive=root/'g1-metadata.tar.gz'
assert not archive.exists()
with tarfile.open(str(archive),'x:gz') as output:
    for path in sorted(root.glob('e3-logits-g1-*')):
        if not path.is_dir() or not (path/'sample.json').is_file():continue
        result={}
        for child in sorted(path.iterdir()):
            if not child.is_file():continue
            if child.suffix=='.json':output.add(str(child),arcname=str(child.relative_to(root)))
            digest=hashlib.sha256()
            with child.open('rb') as stream:
                for chunk in iter(lambda:stream.read(8*1024**2),b''):digest.update(chunk)
            result[child.name]={'sha256':digest.hexdigest(),'bytes':child.stat().st_size}
        manifest[path.name]=result
    for path in sorted(root.glob('g1-*.json')):
        if path.is_file():output.add(str(path),arcname=path.name)
(root/'g1-raw-index.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'samples':len(manifest),'files':sum(len(files) for files in manifest.values()),'metadata_archive':str(archive)}))
