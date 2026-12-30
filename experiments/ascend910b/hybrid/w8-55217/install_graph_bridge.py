"""Transform only the audited 46d2234a implementation into an opt-in device pager."""
from pathlib import Path
import shutil
root=Path('sglang/python/sglang/srt/hardware_backend/npu/moe');f=root/'w8_paged_layer.py';s=f.read_text()
def replace(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
replace('class W8PagedLayer:', '''from .mapped_bank_w8 import MappedBank, admit_layer
from sglang.kernels.ops.moe.fast_decide import fast_decide
from sglang.kernels.ops.moe.compact_page_in import compact_page_in

class W8PagedLayer:''')
replace('and args.disable_cuda_graph',''); replace('        fields=[getattr', '''        self.device_pager=os.environ.get('STRATA_W8_DEVICE_PAGER','0')=='1'
        if not self.device_pager and not args.disable_cuda_graph:raise ValueError('host pager requires eager')
        self.banks=[]
        fields=[getattr''')
replace("        if shutil.disk_usage(root).free<need+2**30:","        if self.device_pager:admit_layer(need,self.layer)\n        if not self.device_pager and shutil.disk_usage(root).free<need+2**30:")
replace("            fh=(root/f'{self.layer}-{name}.nzrow').open('x+b');fh.truncate(width*self.e);view=mmap.mmap(fh.fileno(),0);host=torch.frombuffer(view,dtype=torch.uint8).reshape(self.e,width)\n            self.files.append(fh);self.views.append(view);self.host.append(host)","""            if self.device_pager:
                bank=MappedBank(self.e,width);self.banks.append(bank);host=bank.tensor
            else:
                fh=(root/f'{self.layer}-{name}.nzrow').open('x+b');fh.truncate(width*self.e);view=mmap.mmap(fh.fileno(),0);host=torch.frombuffer(view,dtype=torch.uint8).reshape(self.e,width)
                self.files.append(fh);self.views.append(view)
            self.host.append(host)""")
replace('            view.flush();view.madvise','            if self.device_pager:bank.register()\n            else:view.flush();view.madvise')
replace("        print(f'STRATA_STORE layer={self.layer} slots={k} bytes={need} backend=acl_sync_mmap',flush=True)","""        if self.device_pager:
            dev=self.fields[0].device
            vec=lambda vals,dt=torch.int32:torch.tensor(vals,device=dev,dtype=dt)
            self.src=vec([0]*k);self.dst=torch.empty_like(self.src);self.cnt=vec([0]);self.se=vec([-1]*k);self.es=vec([-1]*self.e);self.ages=vec([0]*k);self.step=vec([0])
            self.hosts=vec([b.dva for b in self.banks],torch.int64);self.slots=vec([w.untyped_storage().data_ptr() for w in self.fields],torch.int64);self.widths=vec(widths,torch.int64);self.layout=[(w//4,4) for w in widths]
        print(f'STRATA_STORE layer={self.layer} slots={k} bytes={need} backend={"acl_mapped_device" if self.device_pager else "acl_sync_mmap"}',flush=True)""")
replace('        ids=topk.topk_ids.int();weights=topk.topk_weights; flat=', '''        ids=topk.topk_ids.int();weights=topk.topk_weights
        if self.device_pager and 0<ids.numel()<=self.k:
            T=ids.numel();rid=torch.empty_like(ids);rw=torch.empty_like(weights)
            fast_decide[(1,)](ids,weights,self.step,self.se,self.es,self.ages,self.src,self.dst,self.cnt,rid,rw,T=T,E=self.e,K=self.k,BLOCK_T=1<<(T-1).bit_length(),BLOCK_K=1<<(self.k-1).bit_length())
            compact_page_in(self.hosts,self.slots,self.widths,self.src,self.dst,self.cnt,layout=self.layout)
            return native(x,rid,rw,self.fields)
        if self.device_pager:
            # Host-driven prefill overwrites slots. Invalidate BOTH ownership views
            # before using this path; the next captured decode must see no stale IDs.
            self.se.fill_(-1);self.es.fill_(-1);self.ages.zero_();self.step.zero_();self.ctl=EagerSlots(self.k)
        flat=''')
f.write_text(s);shutil.copyfile('mapped_bank_w8.py',root/'mapped_bank_w8.py')
