"""Submit frozen C1/C4/C8/C16 B0 prompts only, bypass the C1 reference-generation loop."""
from pathlib import Path
from batch_v2 import generate
import json,sys

out=Path(sys.argv[1]);reference=Path(sys.argv[2]);refs=json.loads((reference/'batch-references.json').read_text()); prompts=refs['prompts'];results=[]
for size in (1,4,8,16):
    marker=out/'batch-probe';marker.write_text(str(size))
    try: rows=generate(prompts[:size])
    finally:marker.unlink(missing_ok=True)
    (out/f'batch-{size}.json').write_text(json.dumps(rows))
    exact=[r['output_ids']==refs['responses'][i]['output_ids'] and r['meta_info']['finish_reason']['type']=='stop' for i,r in enumerate(rows)]
    results.append(dict(c=size,success=len(rows),exact=sum(exact)));(out/'batch-summary.json').write_text(json.dumps(results,indent=2)); assert len(rows)==size and all(exact)
