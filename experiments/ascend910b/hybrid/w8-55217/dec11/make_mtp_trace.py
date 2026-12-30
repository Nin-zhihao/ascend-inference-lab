"""Inject read-only, C1 eager MTP observability in two modules extracted from the pinned image."""
import hashlib
import sys
from pathlib import Path

p=Path(sys.argv[1]); f=p/'eagle_utils.py'; g=p/'spec_utils.py'
assert hashlib.sha256(f.read_bytes()).hexdigest()=='7998e60c335e7e0e7bcdc4fa6403c2d697128077491858e810c37af6de1a3df7'
assert hashlib.sha256(g.read_bytes()).hexdigest()=='58bd378c7444a7fdd6f0aa7b1ddf4b21e4ceb30553e5fc6a988709a46d7eb8fa'
s=f.read_text(); pivot='''            topk=verify_input.tree_topk,
        )

        if _is_hip:''';assert s.count(pivot)==1
f.write_text(s.replace(pivot,'''            topk=verify_input.tree_topk,
        )
        from strata_mtp_trace import record_verify
        record_verify(batch.seq_lens, candidates, next_token_logits, predict, accept_index, num_correct_drafts)

        if _is_hip:'''))
s=g.read_text();pivot='''        if hasattr(attn_backend, "update_mamba_state_after_mtp_verify"):
''';assert s.count(pivot)==1
g.write_text(s.replace(pivot,'''        from strata_mtp_trace import record_commit
        record_commit(accept_lens, accept_index, last_correct_step_indices, batch.req_pool_indices[:bs], attn_backend)
''' + pivot))
