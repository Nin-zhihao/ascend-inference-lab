import json, os, subprocess, sys, hashlib, pathlib, shlex, time

TARGET = os.environ.get('STRATA_TARGET', 'labuser@x86-lab.invalid')
OLD = os.environ.get('STRATA_SOURCE', 'arm-lab.invalid')
ROOT = '/home/labuser/workspace/strata-910b-migration-20261203'
W4_EXISTING = '/home/labuser/workspace/quantization/qwen36-35b-w4a8-20261019/output-v3'
W8_EXISTING = '/home/labuser/.cache/modelscope/models/Eco-Tech--Qwen3.6-35B-A3B-w8a8/snapshots/master'
W4_CANON = ROOT + '/models/w4-canonical'
W8_LINK = ROOT + '/models/w8-canonical'
OLDROOT = '/home/armuser/strata-910b-poc-20261116'


def run_ssh(host, command, check=True, capture=True):
    args = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', host, command]
    return subprocess.run(args, check=check, text=True, capture_output=capture)


def relay_tar(src_host, src_path, dst_host, dst_path, excludes=()):
    ex = ' '.join('--exclude=' + shlex.quote(x) for x in excludes)
    src = f"sudo tar --numeric-owner --xattrs --acls {ex} -cf - -C {shlex.quote(src_path)} . | zstd -T0 -c"
    dst = f"sudo mkdir -p {shlex.quote(dst_path)} && zstd -T0 -d | sudo tar --no-same-owner --no-same-permissions -x -C {shlex.quote(dst_path)}"
    p1 = subprocess.Popen(['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',src_host,src], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',dst_host,dst], stdin=p1.stdout)
    p1.stdout.close()
    rc2 = p2.wait(); rc1 = p1.wait()
    if rc1 or rc2: raise RuntimeError(f'relay failed source={rc1} target={rc2}')


def sha256_remote(path, host=TARGET):
    r = run_ssh(host, f"sha256sum -- {shlex.quote(path)}", True)
    return r.stdout.split()[0]


def main():
    print('checking target and source')
    print(run_ssh(TARGET, "hostname; npu-smi info -l; sudo -n docker info --format '{{.ServerVersion}} {{.DriverStatus}}'", True).stdout)
    print(run_ssh(OLD, "hostname; sudo -n test -r /home/armuser/strata-910b-poc-20261116/README.md && echo source-readable", True).stdout)
    run_ssh(TARGET, f"sudo mkdir -p {ROOT}/{{models,w4-manifest,w8-manifest,project,runs,logs,cache}} && sudo chown -R labuser:labuser {ROOT}")
    print('creating immutable W4 canonical links')
    # Hardlink only frozen weight shards; metadata is copied separately.
    cmd = f"set -e; mkdir -p {W4_CANON}; for f in {W4_EXISTING}/*.safetensors; do b=$(basename \"$f\"); sudo ln -f \"$f\" {W4_CANON}/\"$b\"; done; sudo chown -R labuser:labuser {W4_CANON}; sudo chmod a-w {W4_CANON}/*.safetensors"
    run_ssh(TARGET, cmd)
    print('copying canonical W4 metadata from existing target, then refreshing two frozen files')
    run_ssh(TARGET, f"set -e; for f in {W4_EXISTING}/*; do b=$(basename \"$f\"); case \"$b\" in *.safetensors) ;; *) sudo cp -a \"$f\" {W4_CANON}/\"$b\" ;; esac; done")
    # Copy only the two known differing files from the old source using a small compressed relay.
    tmp = '/tmp/strata-w4-meta-20261203'
    run_ssh(OLD, f"rm -rf {tmp}; mkdir -p {tmp}; cp -a /home/armuser/workspace/quantization/qwen36-35b-w4a8-20261118/output-v3/chat_template.jinja {tmp}/; cp -a /home/armuser/workspace/quantization/qwen36-35b-w4a8-20261118/output-v3/tokenizer_config.json {tmp}/")
    relay_tar(OLD, tmp, TARGET, '/tmp')
    run_ssh(TARGET, f"sudo cp -a {tmp}/chat_template.jinja {W4_CANON}/chat_template.jinja; sudo cp -a {tmp}/tokenizer_config.json {W4_CANON}/tokenizer_config.json; sudo chown -R labuser:labuser {W4_CANON}; sudo chmod a-w {W4_CANON}/*")
    run_ssh(OLD, f"rm -rf {tmp}")
    run_ssh(TARGET, f"ln -sfn {W8_EXISTING} {W8_LINK}; sha256sum {W4_CANON}/*.safetensors > {ROOT}/w4-manifest/sha256sums.txt; sha256sum {W8_LINK}/*.safetensors > {ROOT}/w8-manifest/sha256sums.txt")
    print('relaying archived project sources/evidence; excludes caches and generated binaries')
    relay_tar(OLD, OLDROOT, TARGET, ROOT + '/project', excludes=('evidence','cache','*/__pycache__','*.pyc','*.so','*.o'))
    print('writing target snapshot')
    snap = run_ssh(TARGET, "set -e; { hostname; date -Is; uname -a; npu-smi info -l; sudo -n docker version --format '{{json .Server}}'; sudo -n docker image inspect quay.io/ascend/vllm-ascend@sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b --format '{{json .RepoDigests}} {{json .Config.Labels}}'; }", True).stdout
    run_ssh(TARGET, f"cat > {ROOT}/target-snapshot.txt <<'EOF'\n{snap}\nEOF")
    print('migration root ready')

if __name__ == '__main__':
    main()


