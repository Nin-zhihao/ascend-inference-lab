"""Install the previously validated per-route native finalizer in the optional H1 arm."""
from pathlib import Path
root=Path('sglang-hybrid/python/sglang/srt/hardware_backend/npu/moe');p=root/'w8_hybrid_layer.py';s=p.read_text();ref=Path('k-w8-build.ePVlZf/context/python/sglang/srt/hardware_backend/npu/moe/strata_cpu/w8_cpu_layer.py').read_text();helpers=ref[ref.index('def native_hot_rows('):ref.index('class W8CpuLayer:')];(root/'w8_joint_routes.py').write_text('"""Native hot projection and single ordered route combination."""\nimport torch\nfrom .w8_paged_layer import native\n\n'+helpers.rstrip()+'\n')
a='        self.initialized_hot=False';assert s.count(a)==1;s=s.replace(a,'''        self.joint = os.environ.get('STRATA_H_NATIVE_JOINT','0') == '1'
        if self.joint and (self.return_mode != 'H1' or self.policy != 'H'):
            raise ValueError('native joint currently qualified for fixed H1 only')
'''+a)
a="        if mode!='H0':future=self.dispatch.submit(cold_job)";assert s.count(a)==1;s=s.replace(a,'''        if self.joint:
            from .w8_joint_routes import native_hot_rows, finish_joint
            future = self.dispatch.submit(cold_job)
            hot_rows = native_hot_rows(x,slot,self.fields)
            cold = future.result().to(x.device)  # preserve H1 FP32 route transport
            y = finish_joint(hot_rows,(slot<0,cold),ids,weights,x)
            self.steps += 1
            if self.layer==0 and (self.steps<=10 or self.steps%64==0):
                print(f'STRATA_H_FORWARD mode=H1 combine=native_joint rows={len(x)} cold_routes={plan.cold_count} return_bytes={cold.numel()*cold.element_size()}',flush=True)
            return y
'''+a);p.write_text(s)
