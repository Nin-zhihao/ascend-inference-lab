"""Summarize the real single-layer timing, error and allocator data."""
import json
import pathlib
import statistics

root=pathlib.Path(__file__).parent/'evidence'
data=json.loads((root/'e2-host-slots-verified.json').read_bytes())
assert data['passed']
cases={}
for name,rows in data['cases'].items():
    assert len(rows)==data['repeat'] and all(row['bitwise_equal'] for row in rows)
    cases[name]={'median_wall_ms':statistics.median(row['wall_ms'] for row in rows),
                 'median_stage_ms':statistics.median(row['stage_ms'] for row in rows),
                 'h2d_bytes':rows[0]['h2d_bytes'],'misses':rows[0]['misses'],
                 'max_abs_error':max(row['max_abs'] for row in rows)}
result={'scope':'single layer, four token rows, top-8, native fused kernels; not end-to-end',
        'repeats':data['repeat'],'cases':cases,'hbm':data['allocator_check']}
(root/'e2-single-layer-summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
