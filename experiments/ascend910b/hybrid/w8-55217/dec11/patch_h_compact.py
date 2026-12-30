"""Extend the calibrated H1 native finalizer to a serial control and compact cold returns."""
from pathlib import Path
import sys

path=Path(sys.argv[1]);source=path.read_text()
def replace(old,new):
    global source
    if source.count(old)!=1: raise ValueError('Unexpected frozen H source')
    source=source.replace(old,new)
replace("if self.joint and (self.return_mode != 'H1' or self.policy != 'H'):","if self.joint and (self.return_mode not in ('H0','H1','H2') or self.policy != 'H'):")
replace("'native joint currently qualified for fixed H1 only'","'native joint requires a fixed H0, H1 or H2 execution path'")
replace('''            future = self.dispatch.submit(cold_job)
            hot_rows = native_hot_rows(x,slot,self.fields)
            cold = future.result().to(x.device)  # preserve H1 FP32 route transport
            y = finish_joint(hot_rows,(slot<0,cold),ids,weights,x)''','''            future = None if mode == 'H0' else self.dispatch.submit(cold_job)
            hot_rows = native_hot_rows(x,slot,self.fields)
            if future is None:
                # H0 measures the cost with identical arithmetic and no compute overlap.
                torch.npu.current_stream(x.device).synchronize()
                result = cold_job()
            else:
                result = future.result()
            if mode == 'H2':
                # cold_job preserves flattened (token, rank) positions; each is unique.
                # Scatter into the unweighted hot table, then use the same native finalize.
                pos, rows = result
                return_bytes = pos.numel()*pos.element_size() + rows.numel()*rows.element_size()
                hot_rows.index_copy_(0, pos.to(x.device).long(), rows.to(x.device).to(x.dtype))
                identity = torch.arange(ids.numel(),dtype=torch.int32,device=x.device)
                y = torch.ops.npu.npu_moe_finalize_routing(hot_rows.contiguous(),skip1=None,
                    skip2=None,bias=None,scales=weights.to(x.dtype),expanded_src_to_dst_row=identity,
                    export_for_source_row=ids,drop_pad_mode=2)
            else:
                cold = result.to(x.device)
                return_bytes = cold.numel()*cold.element_size()
                y = finish_joint(hot_rows,(slot<0,cold),ids,weights,x)''')
replace("mode=H1 combine=native_joint rows={len(x)} cold_routes={plan.cold_count} return_bytes={cold.numel()*cold.element_size()}","mode={mode} combine=native_joint rows={len(x)} cold_routes={plan.cold_count} return_bytes={return_bytes}")
compile(source,str(path),'exec');path.write_text(source)
