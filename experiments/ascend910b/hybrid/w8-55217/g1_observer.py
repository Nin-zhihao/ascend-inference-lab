"""SGLang eager G1 hook: one sequential request, all vocabulary logits before forcing."""
import json,os
from pathlib import Path
import numpy as np
import torch

def capture(config):
    root=Path('/evidence');marker=root/'g1-active.json';current=None;step=0;ref=None
    def hook(module,args,out):
        nonlocal current,step,ref
        if not marker.exists() or out.next_token_logits is None:return
        spec=json.loads(marker.read_text());name=spec['name'];dst=root/'g1'/name
        if name!=current:current=name;step=0;ref=None
        if step>=32:return
        scores=out.next_token_logits; assert scores.ndim==2 and scores.shape[0]==1 and scores.dtype==torch.float32
        y=scores[0].detach().cpu().contiguous().numpy();assert np.isfinite(y).all();mode=spec['mode'];top=int(y.argmax())
        if mode=='base':
            with (dst/'logits.f32').open('ab') as f:f.write(y.tobytes())
            forced=top;record=dict(step=step,vocab=len(y),top=top)
        else:
            if ref is None:
                ref=np.memmap(Path('/g1-base/g1')/name/'logits.f32',dtype='<f4',mode='r',shape=(32,len(y)))
            target=ref[step];forced=int(target.argmax());delta=np.abs(y-target);bad=int(np.count_nonzero(delta>.01+.01*np.abs(target)))
            record=dict(step=step,vocab=len(y),top=top,forced=forced,max_abs=float(delta.max()),bad_values=bad,finite=True)
            # Keep raw comparison above, then force exactly the same next token for the sampler.
            scores.fill_(-float('inf')); scores[:,forced]=0.
        with (dst/'steps.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        step+=1
    return hook
