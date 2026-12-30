import torch, torch_npu
print('npu', torch.ones(1, device='npu').item(), flush=True)
print('pinned', torch.zeros(8, dtype=torch.int32, pin_memory=True).is_pinned(), flush=True)
