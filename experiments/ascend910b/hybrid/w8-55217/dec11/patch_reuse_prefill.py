"""Patch only the immutable gather pager. Fail closed on source drift."""
import sys
from pathlib import Path

p = Path(sys.argv[1]); src = p.read_text()


def replace(old, new):
    global src
    if src.count(old) != 1:
        raise ValueError(f'unexpected source at {old[:70]}')
    src = src.replace(old, new)


replace("        self.keep_prefill=os.environ.get('STRATA_W8_PUBLISH_PREFILL','0')=='1'", """        self.keep_prefill=os.environ.get('STRATA_W8_PUBLISH_PREFILL','0')=='1'
        self.reuse_prefill = os.environ.get('STRATA_W8_REUSE_PREFILL', '0') == '1'
        if self.reuse_prefill and not (self.keep_prefill and self.gather_prefill):
            raise ValueError('prefill reuse requires published six-field gather slots')""")
replace('        if self.device_pager:\n            # Host-driven prefill', '''        prior = None
        if getattr(self, 'reuse_prefill', False):
            # A decode graph can change ownership without any host code running.
            prior = self.se.cpu().tolist()
        if self.device_pager:
            # Host-driven prefill''')
replace('        if len(distinct)<=self.k:', '''        if prior is not None and len(distinct)>self.k:
            ys, misses, admitted = self._reuse_waves(x, ids, weights, flat, prior)
        elif len(distinct)<=self.k:''')
# The installed class ends with __call__. Keep its original non-reuse execution intact.
assert src.rstrip().endswith('return ys.to(x.dtype)')
src += '''
    def _reuse_waves(self, x, ids, weights, flat, prior):
        from collections import Counter
        from .prefill_reuse_plan import schedule

        ops = torch.ops.npu
        freq = Counter(flat)
        misses, waves, published = schedule(prior, [freq[e] for e in range(self.e)], self.k)
        quant, idx, counts, scale = ops.npu_moe_init_routing_v2(
            x, ids, active_num=ids.numel(), expert_num=self.e,
            expert_tokens_num_type=1, expert_tokens_num_flag=True,
            active_expert_range=[0, self.e], quant_mode=1)
        outputs = {}
        for lo, start, size, load in waves:
            if load:
                n = len(load)
                self.src[:n].copy_(torch.tensor(load, dtype=torch.int32, device='cpu'))
                self.dst[:n].copy_(torch.tensor([e-lo for e in load], dtype=torch.int32, device='cpu'))
                self.cnt.fill_(n)
                compact_page_in(self.hosts, self.slots, self.widths, self.src, self.dst,
                                self.cnt, layout=self.layout)
            hi = min(lo+self.k, self.e)
            group = counts[lo:hi].long()
            group = torch.nn.functional.pad(group, (0, self.k-len(group))) if len(group)<self.k else group

            def project(values, scales, j):
                return ops.npu_grouped_matmul([values], [self.fields[j]], scale=[self.fields[j+1]],
                    per_token_scale=[scales], group_list=group, split_item=2, group_type=0,
                    group_list_type=1, output_dtype=x.dtype)[0]

            gu = project(quant[start:start+size], scale[start:start+size], 0)
            aq, asc = ops.npu_dequant_swiglu_quant(gu, quant_mode=1, activate_left=True)
            outputs[lo] = project(aq, asc, 3)
        # The routing kernel sorted by logical expert. Restore that exact order
        # even when the physical copy and GMM waves were executed in reverse.
        joined = torch.cat([outputs[lo] for lo in sorted(outputs)])
        y = ops.npu_moe_finalize_routing(joined, skip1=None, skip2=None, bias=None,
            scales=weights.to(x.dtype), expanded_src_to_dst_row=idx,
            export_for_source_row=ids, drop_pad_mode=2)
        return y, misses, published
'''
p.write_text(src)
