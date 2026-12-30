"""Prepare reuse-specific long-workload launchers from pinned equal-budget qualification scripts."""
from pathlib import Path
import hashlib
import sys

HASHES={'primary':'5ce58a4f616538bf5e559c37f6f104baaf409380051a20cfd950e6ddfe3f3e51','g2':'d7dc151db0d07b14dc46b66332016f32bc7758b54ea34a6370dd19bdd20d321c','formal':'a9f61a5b8e27f4c7ce86236c1873371d2ab7131eb946f88dab946d9fa854635e'}
IMAGE='sha256:3b55ad41910c2e3e8af3aadf297d98310f5d63f8144b3eb692d9d541e27c72a5'

def prepare(root):
    for stage,digest in HASHES.items():
        data=Path(f'run_graph_{stage}_chunk16k.sh').read_bytes();assert hashlib.sha256(data).hexdigest()==digest
        s=data.decode(); old='if [[ $role == graph-gather ]];then image=$(cat p-graph-build.GW3xe9/image.id);fi'; assert s.count(old)==1
        s=s.replace(old,'if [[ $role == graph-gather ]];then image=$(cat p-reuse-prefill.kinN9F/image.id);test "$image" = '+IMAGE+';fi')
        old='launch=("${docker[@]}" run -d';assert s.count(old)==1
        s=s.replace(old,'if [[ $role == graph-gather ]];then extra+=(-e STRATA_W8_REUSE_PREFILL=1);fi\n'+old)
        assert '--max-total-tokens 517504' in s and '--chunked-prefill-size 16384 --mem-fraction-static 0.7731040624999999' in s
        (root/f'{stage}.sh').write_text(s)
    for name in ('check_npu_idle.py','watch_host_cpu.py','watch_p_memory.py'):
        (root/name).symlink_to(Path(name).resolve())

if __name__=='__main__':prepare(Path(sys.argv[1]))
