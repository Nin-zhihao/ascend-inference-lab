"""Package exact W8 experiment build contexts and prove their Git sources recover from the pinned base."""
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

BASE='8993f790be4cb25a955d90c9cde6882d2dcddb99'
STOCK='sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5'
BUILDS=[('B0','rollback-rebuild.fAjT8L','stock'),('P-sync','p-eager-build.HEwt1n','B0'),('P-gather','p-graph-build.GW3xe9','B0'),('K','k-w8-build.IfxwJL','B0'),('H','h-w8-build.Z5mZgb','B0'),('P-small','p-small-gather.uv2OP8','P-gather'),('K-chunk','k-chunk-build.rWPCWN','K'),('H-compact','h-compact-build.2nTjIC','H'),('P-reuse','p-reuse-prefill.kinN9F','P-gather'),('P-waves','p-decode-waves.n0WEQm','P-gather'),('H-hot-graph','h-hot-projection.cPlIqG','H-compact')]
BUNDLES=['dec11-sources.636426/sglang.bundle','dec11-sources.636426/sglang-cpu.bundle','dec11-sources.636426/sglang-hybrid.bundle','h-compact-build.2nTjIC/compact.bundle','p-reuse-prefill.kinN9F/reuse.bundle','p-decode-waves.n0WEQm/decode-waves.bundle','h-hot-projection.cPlIqG/hot-projection.bundle']


def call(*args):return subprocess.check_output(list(map(str,args)),stderr=subprocess.PIPE)

def pack(root,out):
    out.mkdir(exist_ok=False);repo=out/'recovered.git';call('git','init','--bare',repo)
    git=lambda *args:call('git','-C',repo,*args)
    # A local transport, no shared alternates or ambient worktree objects.
    git('fetch','--no-tags','--depth=1',root.joinpath('sglang').as_uri(),BASE)
    git('update-ref','refs/heads/upstream-base',BASE)
    package=out/'strata-w8';package.mkdir(); assets=package/'bundles';assets.mkdir()
    for i,rel in enumerate(BUNDLES):
        origin=root/rel;target=assets/origin.name;shutil.copyfile(origin,target)
        refs=git('bundle','list-heads',target).decode().splitlines();git('bundle','verify',target)
        for line in refs:
            sha,ref=line.split();dest=f'refs/recovered/{i}/{ref.removeprefix("refs/heads/")}';git('fetch','--no-tags',target,f'{ref}:{dest}');assert git('rev-parse',dest).decode().strip()==sha
    assert not (repo/'objects/info/alternates').exists();images={'stock':STOCK};runs=[]
    for role,run,parent in BUILDS:
        p=root/run;image=(p/'image.id').read_text().strip();info=json.loads(call('sudo','-n','docker','image','inspect',image))[0];assert info['Id']==image
        parents=re.findall(r'Step \d+/\d+ : FROM [^\n]+\n ---> ([0-9a-f]{12})', (p/'build.log').read_text());assert parents and all(images[parent].startswith('sha256:'+x) for x in parents)
        sha=(p/'source').read_text().strip() if role!='B0' else None
        if sha:
            assert info['Config']['Labels']['org.strata.source']==sha;git('cat-file','-e',sha+'^{commit}');git('merge-base','--is-ancestor',BASE,sha);git('update-ref','refs/heads/replay/'+role,sha)
        context=p/'context';dest=package/'contexts'/role;dest.mkdir(parents=True);files=[]
        for f in sorted(context.rglob('*')):
            if not f.is_file() or '__pycache__' in f.parts:continue
            assert not f.is_symlink();rel=f.relative_to(context);target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,target);data=target.read_bytes();logical=None
            if sha and f.name!='Dockerfile':
                logical=rel.as_posix()
                if rel.parts[0]!='python':
                    copies=[line.split() for line in (context/'Dockerfile').read_text().splitlines() if line.startswith('COPY ')]
                    destpath,=[parts[-1] for parts in copies if f.name in parts[1:-1]]
                    assert destpath.startswith('/sgl-workspace/sglang/')
                    logical=destpath.removeprefix('/sgl-workspace/sglang/')+(f.name if destpath.endswith('/') else '')
                assert git('show',sha+':'+logical)==data,(role,logical)
            files.append(dict(path=rel.as_posix(),git_path=logical,sha256=hashlib.sha256(data).hexdigest()))
        images[role]=image;runs.append(dict(role=role,image=image,source=sha,parent=parent,parent_image=images[parent],context_files=files))
    manifest=dict(base_git=BASE,stock=STOCK,stock_repository=json.loads(call('sudo','-n','docker','image','inspect',STOCK))[0]['RepoDigests'],builds=runs,bundles=[Path(x).name for x in BUNDLES],scope='Exact Docker inputs from pinned experiments. Git overlay recovery verified from shallow upstream base. Weight files, base image and device SDK binaries are not shipped. Untracked bytecode generated after Docker builds is excluded. Rebuilding from these contexts does not by itself qualify an image on the NPU.')
    (package/'manifest.json').write_text(json.dumps(manifest,indent=2));shutil.copyfile(root/'rebuild_w8_delivery.py',package/'rebuild.py');(package/'files.sha256').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(package).as_posix()}\n' for f in sorted(package.rglob('*')) if f.is_file()))
    with tarfile.open(out/'strata-w8-builds.tar.gz','w:gz') as t:t.add(package,arcname='strata-w8')
    (out/'audit.json').write_text(json.dumps(dict(base=BASE,bundles=len(BUNDLES),builds=len(runs),context_files=sum(len(r['context_files']) for r in runs),archive_sha256=hashlib.sha256((out/'strata-w8-builds.tar.gz').read_bytes()).hexdigest(),verified_source_branches=git('for-each-ref','--format=%(objectname) %(refname:short)','refs/heads/replay').decode().splitlines()),indent=2))

if __name__=='__main__':pack(Path.cwd(),Path(sys.argv[1]).resolve())
