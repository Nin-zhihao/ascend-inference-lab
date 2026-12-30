"""Host-only observations at B0 admission branches. Restrict logging to near-C16 batches."""
import json
from pathlib import Path
from collections import Counter

_counts = Counter()


def log_decision(s, batch, reason, adder, result):
    if len(batch.reqs)<12 or not s.waiting_queue:
        return
    # An already-full decode step may repeat thousands of times. Sample the
    # first occurrence and every 128th per shape/branch in this diagnostic run.
    key=(reason,len(batch.reqs),len(s.waiting_queue))
    _counts[key]+=1
    if reason in ('already_full','min_free_slots_delayer') and (_counts[key]-1)%128:
        return
    pool=s.req_to_token_pool
    rec=dict(branch=reason,occurrence=_counts[key],running=len(batch.reqs),waiting=len(s.waiting_queue),
             full=batch.batch_is_full,chunked=s.chunked_req is not None,
             free_request_slots=pool.available_size(),admissible=s.get_num_allocatable_reqs(len(batch.reqs),running_batch=batch),
             result=getattr(result,'name',None))
    if adder is not None:
        rec.update(added=len(adder.can_run_list),rem_input=adder.rem_input_tokens,rem_chunk=adder.rem_chunk_tokens,
                   rem_total=adder.rem_total_tokens,rem_mamba_slots=adder.rem_mamba_slots)
    with Path('/evidence/admission.jsonl').open('a') as f:
        print(json.dumps(rec),file=f)
