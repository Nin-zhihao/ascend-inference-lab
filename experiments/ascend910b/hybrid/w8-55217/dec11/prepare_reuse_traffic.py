"""Add counters to an isolated copy of the exact measured reuse layer and graph service launcher."""
import hashlib,sys
from pathlib import Path
from prepare_reuse_qualification import IMAGE

def replace(s,x,y):
    assert s.count(x)==1,x;return s.replace(x,y)

def prepare(q):
    p=Path('p-reuse-prefill.kinN9F/context/w8_paged_layer.py');s=p.read_text();s=replace(s,'        self.calls+=1', '''        self._traffic_snapshot = dict(rows=len(x), calls=self.calls+1, misses=misses,
            path=('fit' if len(distinct)<=self.k else ('reuse_waves' if prior is not None else 'gather_waves')))
        self.calls+=1''');(q/'layer.py').write_text(s)
    orig=Path('run_graph_g2_service.sh').read_bytes();assert hashlib.sha256(orig).hexdigest()=='3bf894beb3d6a6e0e0171340a933f8a5562b1c0dd47ba239ce7ef2d08d8c5f94';s=orig.decode();s=replace(s,'if [[ $role == graph-gather ]];then image=$(cat p-graph-build.GW3xe9/image.id);fi','if [[ $role == graph-gather ]];then image=$(cat p-reuse-prefill.kinN9F/image.id);test "$image" = '+IMAGE+';fi');s=replace(s,'/$scope-$role.XXXXXX','/traffic-$role.XXXXXX');s=replace(s,'$PWD/g2_graph_observer.py:/tmp/g2_graph_observer.py:ro','$PWD/reuse_traffic_observer.py:/tmp/g2_graph_observer.py:ro');path='/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/w8_paged_layer.py';s=replace(s,'launch=("${docker[@]}" run -d',f'''test "$(sudo -n docker run --rm --pull=never --network none --entrypoint sha256sum "$image" {path} |cut -d' ' -f1)" = {hashlib.sha256(p.read_bytes()).hexdigest()}
extra+=(-v "$(dirname "$0")/layer.py:{path}:ro" -e STRATA_W8_REUSE_PREFILL="${{STRATA_COMPARE_REUSE:?}}")
launch=("${{docker[@]}}" run -d''');s=replace(s,'python3 g2_graph_window.py "$out" "$dataset/mixed-domain-1024.json"','python3 reuse_traffic_window.py "$out" "$dataset/mixed-domain-1024.json"');(q/'runner.sh').write_text(s)
    for probe in ('check_npu_idle.py','watch_host_cpu.py','watch_p_memory.py'):(q/probe).symlink_to(Path(probe).resolve())

if __name__=='__main__':prepare(Path(sys.argv[1]).resolve())
