#!/usr/bin/env bash
# Early same-workload C8 comparison before the two full, long screen sweeps.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
if [[ ${1:-} == resume-audit ]];then
    exec 8>"$q/quick-c8-repair.lock";flock -n 8 || exit 1
    [[ ! -e $q/quick-c8-repair.started ]] || exit 0
    old=$(cat "$q/quick-c8.started");[[ $old == same-c8.IxojgZ && $(cat "$old/exit") == 1 ]];test "$(cat "$old/order")" = 'base same-c8-base.5RPrZR'
    python3 compare_same_c8.py "$old" > /dev/null
    out=$(mktemp -d same-c8-repair.XXXXXX);echo "$out" > "$q/quick-c8-repair.started";cp "$old/order" "$out/order"
else
    exec 8>"$q/quick-c8.lock";flock -n 8 || exit 1
    [[ ! -e $q/quick-c8.started ]] || exit 0
    out=$(mktemp -d same-c8.XXXXXX);echo "$out" > "$q/quick-c8.started"
fi
trap 'echo "$?" > "$out/exit"' EXIT
run_arm() {
    local role=$1 run
    W8_SERVICE_SCOPE=same-c8 bash run_eager_screen.sh "$role" g1-candidate.3hVkQW > "$out/$role.log" 2>&1
    run=$(basename "$(tail -1 "$out/$role.log")");[[ $run =~ ^same-c8-$role\.[A-Za-z0-9]{6}$ ]]
    echo "$role $run" >> "$out/order"
    python3 compare_same_c8.py "$out" > "$out/summary.next";mv -T "$out/summary.next" "$out/summary.json"
}
if ! bash run_k_router_quant.sh;then echo 'CPU versus routed quantization probe incomplete; see per-stage results.' >&2;fi
if [[ ${1:-} != resume-audit ]];then run_arm base;fi
run_arm candidate
run_arm ring
if bash qualify_bulk_service.sh;then
    if [[ -s $q/bulk-service.started ]];then
        bulk=$(cat "$q/bulk-service.started")
        if [[ $(cat "$bulk/exit") == 0 ]];then run_arm mapped-eager;run_arm bulk-eager;fi
    fi
else echo 'Registered prefill did not qualify; retaining independent arms.' >&2;fi
if ! bash retry_registered_graph.sh retry-capture;then echo 'Graph capture retry did not qualify; see recorded exit.' >&2;fi
graph_tag=graph-reclaim-admission
if [[ -s $q/graph-reclaim-capture.started ]];then graph_tag=graph-reclaim-capture;fi
if [[ -s $q/$graph_tag.started ]];then
    graph=$(cat "$q/$graph_tag.started")
    if [[ -s $graph/graph.json && $(cat "$graph/exit") == 0 ]];then run_arm graph-base;run_arm graph-mapped;fi
fi
if ! bash qualify_h_joint.sh;then echo 'Joint H1 precision check did not qualify; retain earlier throughput controls.' >&2;fi
