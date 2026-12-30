#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d ordered40.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
b=run_graph_g2_service.sh;test "$(sha256sum "$b"|cut -d' ' -f1)" = 3bf894beb3d6a6e0e0171340a933f8a5562b1c0dd47ba239ce7ef2d08d8c5f94
sed -e 's/python3 g2_graph_window.py /python3 ordered40_w8.py /' "$b" > "$out/runner.sh";grep -Fq 'python3 ordered40_w8.py ' "$out/runner.sh";bash -n "$out/runner.sh"
for probe in check_npu_idle.py watch_host_cpu.py watch_p_memory.py;do ln -s "$(realpath "$probe")" "$out/$probe";done
runs=()
for role in graph-base graph-gather;do
 W8_SERVICE_SCOPE=graph-g2 bash "$out/runner.sh" "$role" g1-candidate.3hVkQW > "$out/$role.log" 2>&1
 r=$(basename "$(tail -1 "$out/$role.log")");[[ $r =~ ^graph-g2-graph-(base|gather)\.[a-zA-Z0-9]{6}$ ]];echo "$role $r" >> "$out/order";runs+=("$r")
done
python3 audit_ordered40.py "${runs[@]}" > "$out/result.json"
