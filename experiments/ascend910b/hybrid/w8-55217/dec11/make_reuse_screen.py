"""Create a narrow frozen C8 service launcher for the reuse-only differential."""
import hashlib
import sys
from pathlib import Path

base,out=map(Path,sys.argv[1:]);raw=base.read_bytes();assert hashlib.sha256(raw).hexdigest()=='58993e9a021a967264fa48b079d410bd015e919ae43cecc7ebe36ed2e64994f8';src=raw.decode()

def replace(a,b):
    global src
    assert src.count(a)==1,a;src=src.replace(a,b)

replace('role=${1:?base or candidate};', '''[[ $1 == graph-gather && ${W8_SERVICE_SCOPE:-} == same-c8 ]]
reuse=${STRATA_COMPARE_REUSE:?0 or 1}; [[ $reuse == 0 || $reuse == 1 ]]
role=${1:?base or candidate};''')
replace('if [[ $role == graph-gather ]];then image=$(cat p-graph-build.GW3xe9/image.id);fi', '''if [[ $role == graph-gather ]];then
        image=$(cat p-reuse-prefill.kinN9F/image.id);test "$image" = sha256:3b55ad41910c2e3e8af3aadf297d98310f5d63f8144b3eb692d9d541e27c72a5
    fi''')
replace('launch=("${docker[@]}" run -d', '''extra+=(-e STRATA_W8_REUSE_PREFILL="$reuse")
launch=("${docker[@]}" run -d''')
out.write_text(src)
