from itertools import islice
import json
from pathlib import Path
import sys

run, expected_input, expected_count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
details = [json.loads(line) for path in run.rglob('*_details.jsonl') for line in path.read_text().splitlines() if line.strip()]
invalid = [dict(id=row.get('id'),input=row.get('input_tokens'),output=row.get('output_tokens'),success=row.get('success')) for row in details if row.get('input_tokens') != expected_input or row.get('output_tokens') != 1024 or row.get('success') is not True]
dataset = run.parents[4] / 'datasets' / f'{expected_input}{"-warm" if run.name == "warm" else ""}.jsonl'
with dataset.open() as source:
    prompts = [json.loads(line)['question'] for line in islice(source, expected_count)]
by_id = {row.get('id'): row.get('input') for row in details}
prompt_match = len(prompts) == expected_count and len(by_id) == expected_count and all(
    by_id.get(index) == prompt for index, prompt in enumerate(prompts)
)
summary = sorted(str(path.relative_to(run)) for path in run.glob('aisbench/*/performances/*/*.csv'))
native = json.loads((run / summary[0]).with_suffix('.json').read_text()) if len(summary) == 1 else {}
counts = {name: native.get(name, {}).get('total') for name in ('Total Requests','Success Requests','Failed Requests','Total Input Tokens','Total Generated Tokens')}
observed = (expected_count, expected_count, 0, expected_input * expected_count, 1024 * expected_count)
native_valid = tuple(counts.values()) == observed
request_budget = 5 * int(run.parent.name[1:]) if run.name == "r1" else expected_count
result = dict(expected=expected_count, observed=len(details), invalid=invalid, summaries=summary, native_valid=native_valid, prompt_match=prompt_match, planned_formal_requests=request_budget, request_budget_valid=expected_count == request_budget)
(run/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
if len(details)!=expected_count or invalid or not native_valid or not prompt_match or expected_count != request_budget:
    raise SystemExit(1)
