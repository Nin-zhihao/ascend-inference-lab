#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d graph-g5-series.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
python3 - <<'PY'
from pathlib import Path
import json
assert json.loads(Path('qualification-dec11.feYQS2/gather-verification.json').read_bytes())['passed'] and json.loads(Path('graph-g2-series.F6Nte4/result.json').read_bytes())['all_three_meet_threshold']
PY
python3 make_graph_soak.py run_graph_g2_service.sh "$out/runner.sh";for f in check_npu_idle.py watch_host_cpu.py watch_p_memory.py;do ln -s "$(realpath "$f")" "$out/$f";done
sha256sum "$out/runner.sh" graph_soak_observer.py audit_graph_soak.py run_w8_soak.py w8_service_cell.py > "$out/inputs.sha256"
W8_SERVICE_SCOPE=graph-g2 bash "$out/runner.sh" graph-gather g1-candidate.3hVkQW > "$out/launch.log" 2>&1
r=$(basename "$(tail -1 "$out/launch.log")");[[ $r =~ ^g5-gather-graph\.[a-zA-Z0-9]{6}$ ]];echo "$r" > "$out/run";python3 audit_graph_soak.py "$r" > "$out/result.json"
