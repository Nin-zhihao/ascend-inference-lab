"""Conditional hardware envelope for applying the current C8/C16 graph pager to Flash."""
import hashlib
import json
import math
from pathlib import Path

root=Path(__file__).resolve().parent
meta=(root.parent/'flash-budget-inputs.json').read_bytes()
q=json.loads(meta);budget=json.loads((root/'evidence/flash-w8-projection.json').read_bytes());c=q['config'];gib=2**30
assert hashlib.sha256(meta).hexdigest()==budget['metadata_sha256']; assert c['num_experts_per_tok']==6
row=budget['single_expert_bytes'];layers=c['num_hidden_layers'];experts=c['n_routed_experts'];total=row*layers*experts
available=(q['target']['npu_total_MiB']-q['target']['npu_idle_used_MiB'])*2**20
out=[]
for concurrency in (1,4,8,16):
    for token_rows_per_request in (1,3):
        rows=concurrency*token_rows_per_request
        # Current decode pager dispatch explicitly requires ids.numel() <= k, even when IDs repeat.
        slots=rows*c['num_experts_per_tok'];dispatch=slots<=experts;device=layers*min(slots,experts)*row
        out.append(dict(c=concurrency,mode='decode' if token_rows_per_request==1 else 'hypothetical MTP2 target verification',
            routed_token_rows=rows,route_entries=slots,pager_dispatch_possible_with_one_wave=dispatch,
            device_experts_GiB=device/gib,remaining_device_GiB=(available-device)/gib,
            expert_only_aggregate_card_lower_bound=math.ceil(device/available),
            cold_only_host_GiB=(total-device)/gib))
print(json.dumps(dict(metadata_sha256=budget['metadata_sha256'],usable_card_GiB=available/gib,
    six_field_bytes_per_expert=row,all_experts_registered_GiB=total/gib,
    host_lower_bounds_GiB=dict(pager_bank_plus_3GiB_container_reserve=total/gib+3,
    pager_bank_plus_container_reserve_plus_16GiB_outside_container=total/gib+3+16),
    cases=out,scope='Arithmetic lower bounds for applying the 35B single-wave guard to 43x256 Flash experts, TP1, Top6. Slots chosen as mathematical minima; the current Qwen implementation/manifest does not accept these Flash shapes. MTP2 is a shape illustration only. Per-card idle from recorded host. Excludes dense/shared weights, attention, graph pool, actual Flash metadata/padding, KV/GDN, staging, OS and other jobs. Aggregate card count assumes even division; no distributed implementation or interconnect scaling claim. Host reserves distinguish the preflight 3-GiB container guard and an illustrative 16-GiB external margin; actual runtime and page mapping require measured budgets.'),indent=2))
