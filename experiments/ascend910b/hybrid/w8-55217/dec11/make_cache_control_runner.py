"""Generate a paired cache-controlled service runner from the exact measured launcher."""
import hashlib
import sys
from pathlib import Path

path=Path(sys.argv[1]); src=path.read_bytes();assert hashlib.sha256(src).hexdigest()=='58993e9a021a967264fa48b079d410bd015e919ae43cecc7ebe36ed2e64994f8'; text=src.decode()

def replace(old,new):
    global text
    assert text.count(old)==1,old
    text=text.replace(old,new)

replace('graph_ext=(-v "$PWD/$gg/triton:/root/.cache/sglang/triton" -e STRATA_W8_GATHER_WAVE=1)','graph_ext=(-e STRATA_W8_GATHER_WAVE=1)')
replace('launch=("${docker[@]}" run', '''[[ $scope == same-c8 && ( $role == graph-gather || $role == gather-eager ) ]]
cache=$(realpath "${W8_CACHE_COPY:?}"); test -d "$cache"
extra+=(-v "$cache:/root/.cache/sglang/triton")
launch=("${docker[@]}" run''')
replace('if [[ $scope == same-c8 ]];then\n    python3 w8_service_cell.py', '''if [[ $scope == same-c8 ]];then
    python3 w8_service_cell.py "$dataset" "$out/warmup/1024-128-c8" "$name" 1024 8 --domain mixed-domain --quick-output 128 > "$out/warmup.log" 2>&1
    sudo -n python3 seal_binary_cache.py "$cache" > "$out/cache-before.json"
    python3 w8_service_cell.py''')
replace('128 > "$out/cells.log" 2>&1\n    exit 0','128 > "$out/cells.log" 2>&1\n    sudo -n python3 seal_binary_cache.py "$cache" > "$out/cache-after.json"\n    python3 ordered40_w8.py "$out" "$dataset/mixed-domain-1024.json" > "$out/ordered40.log" 2>&1\n    exit 0'); path.write_text(text)
