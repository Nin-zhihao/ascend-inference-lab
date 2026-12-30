"""Small diagnostic records for the eager two-draft target. Called outside performance runs."""
import json
from pathlib import Path


def write(event):
    with Path('/evidence/verify-events.jsonl').open('a') as f:
        print(json.dumps(event), file=f)


def record_verify(seq, candidates, logits, predict, accept, correct):
    top=logits.float().topk(2,dim=-1)
    write(dict(kind='verify',seq=seq.tolist(),candidates=candidates.tolist(),target_ids=top.indices.tolist(),
               scores=top.values.tolist(),predicted=predict.tolist(),accepted_indices=accept.tolist(),correct=correct.tolist()))


def record_commit(lens, idx, last, pool, backend):
    write(dict(kind='state-update',accept_lens=lens.tolist(),accepted_indices=idx.tolist(),
               last_step=last.tolist(),req_pool=pool.tolist(),backend=type(backend).__name__,
               has_update=hasattr(backend,'update_mamba_state_after_mtp_verify')))
