#!/usr/bin/env bash
# Run under the project board lock. Reuse the qualification launcher and client.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
migration=/home/labuser/workspace/strata-910b-migration-20261203
scope=community
image=sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc
role=${1:?candidate or graph-gather}
[[ $role == candidate || $role == graph-gather ]]
plan=$(realpath host-budget.2nejYv/plan.json)
sha=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f
test "$(sha256sum "$plan" | cut -d' ' -f1)" = "$sha"
source <(sed -n '/^out=$(mktemp -d .*scope-.*role/,/^launch=(/ { /^launch=(/!p; }' run_eager_screen.sh)
echo "Starting $role $out"
if [[ $role == candidate ]]; then
    extra=(-v "$out/store:/strata-store" -v "$plan:/strata-slot-plan.json:ro" -e STRATA_W8_PAGED_SLOTS=160 -e STRATA_W8_SLOT_PLAN=/strata-slot-plan.json -e STRATA_W8_SLOT_PLAN_SHA256="$sha" -e STRATA_W8_DEVICE_PAGER=0)
fi
source <(sed -n '/^launch=(/,/^dataset=/p' run_eager_screen.sh)
python3 -u - "$dataset" "$out" "$name" "$role" <<'PY'
import concurrent.futures, datetime, json, subprocess, sys, urllib.request
from pathlib import Path
from w8_service_cell import observed, population, send

root, out = map(Path, sys.argv[1:3])
name, role = sys.argv[3:]
_, prompts, source = population(root, json.loads((root/'manifest.json').read_bytes()), 'mixed-domain', 256, 4, 256)
text = '<|im_start|>user\nWhat is 2 + 2? Reply with only the number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
body = dict(text=text, sampling_params=dict(temperature=0, max_new_tokens=24))
req = urllib.request.Request('http://127.0.0.1:18082/generate', json.dumps(body).encode(), {'Content-Type':'application/json'})
with urllib.request.urlopen(req, timeout=180) as resp:
    short = json.load(resp)
(out/'short-response.json').write_text(json.dumps(short))
print('short:', repr(short['text']))
assert short['text'].strip() == '4'
with concurrent.futures.ThreadPoolExecutor(4) as pool, (out/'requests.jsonl').open('x') as f:
    for offset in (8, 0, 4):
        if offset == 0:
            start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        rows = list(pool.map(send, [(i, prompts[i], 256) for i in range(offset, offset+4)]))
        print('wave', offset, [(r['received'] if r['ok'] else r['error'],round(r['e2e'],2)) for r in rows])
        assert all(r['ok'] for r in rows)
        if offset != 8:
            f.writelines(json.dumps(r)+'\n' for r in rows)
            f.flush()
log = subprocess.check_output(['sudo','-n','docker','logs','--since',start,name], stderr=subprocess.STDOUT).decode(errors='replace')
(out/'server-window.log').write_text(log)
obs = observed(log)
print(obs)
(out/'community.json').write_text(json.dumps(dict(source=source, observed=obs, role=role),indent=2))
assert 4 in obs['decode_rows'] and obs['graph_steps'] == (obs['steps'] if role == 'graph-gather' else 0)
PY
