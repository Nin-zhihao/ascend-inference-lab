"""Exercise actual graph-bound addresses and every byte, including unused W8 offsets."""
import json,sys
from pathlib import Path
import torch,torch_npu
from acl_mapped_rows import MappedRows
from fused_page_in_w8 import W8_WORDS,fused_page_in


def verify():
    torch.set_num_threads(1);torch.npu.set_device(0);banks=[];data=[];slots=[];expected=[];layout=[(w,4) for w in W8_WORDS];rng=torch.Generator().manual_seed(411);out=[]
    try:
        for w in W8_WORDS:
            h=torch.randint(0,256,(9,4*w),generator=rng,dtype=torch.uint8);v=torch.full((5,4*w),0xa7,dtype=torch.uint8);data.append(h);banks.append(MappedRows(h));slots.append(v.npu());expected.append(v)
        ptrs=lambda a:torch.tensor(a,dtype=torch.int64,device='npu');host=ptrs([b.address for b in banks]);dest=ptrs([s.data_ptr() for s in slots]);width=ptrs([w*4 for w in W8_WORDS]);src=torch.zeros(5,device='npu',dtype=torch.int32);dst=torch.zeros_like(src);count=torch.zeros(1,device='npu',dtype=torch.int32)
        def execute():fused_page_in(host,dest,width,src,dst,count,layout)
        execute();torch.npu.synchronize();g=torch.npu.NPUGraph()
        with torch.npu.graph(g):execute()
        for sources,targets in [([4,1,7],[3,4,0]),([],[]),([8,3,7,0,2],[4,2,1,0,3]),([1,0],[0,4]),([],[])]:
            n=len(targets);src.copy_(torch.tensor(sources+[0]*(5-n),dtype=torch.int32));dst.copy_(torch.tensor(targets+[0]*(5-n),dtype=torch.int32));count.fill_(n);g.replay();torch.npu.synchronize()
            for i,s in enumerate(slots):
                for e,v in zip(sources,targets):expected[i][v].copy_(data[i][e]);
                assert torch.equal(s.cpu(),expected[i]),(i,targets)
            out.append(dict(src=sources,dst=targets,verified_bytes=sum(x.numel() for x in slots)))
        return dict(fields=6,source='seeded distinct opaque bytes per field/expert/word',graph_replays=out)
    finally:
        for bank in reversed(banks):bank.close()
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(verify(),indent=2))
