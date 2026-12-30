import os
import time
import datetime
import torch
import torch_npu
import torch.distributed as d

r = int(os.environ['LOCAL_RANK'])
torch.npu.set_device(r)
d.init_process_group('hccl', timeout=datetime.timedelta(seconds=60))
assert d.get_world_size() == 4
device = f'npu:{r}'
for mb in (1, 8, 32, 64):
    x = torch.empty((4, mb*524288), device=device, dtype=torch.float16)
    y = torch.empty_like(x)
    for target in range(4):
        x[target].fill_(10*r + target + 1)
    for _ in range(10):
        d.all_to_all_single(y, x)
    torch.npu.synchronize()
    for src in range(4):
        assert (y[src] == 10*src + r + 1).all().item()
    for rep in range(3):
        d.barrier()
        torch.npu.synchronize()
        start = time.time()
        n = 0
        done = torch.zeros(1,device=device)
        while True:
            for _ in range(64):
                d.all_to_all_single(y, x)
            torch.npu.synchronize()
            n += 64
            if r == 0 and time.time()-start >= 5:
                done.fill_(1)
            d.broadcast(done, 0)
            if done.item():
                break
        os.write(1, f'MESH {mb} {rep} {r} {n} {start} {time.time()}\n'.encode())
    for src in range(4):
        assert (y[src] == 10*src + r + 1).all().item()
    os.write(1, f'PASS {mb} {r}\n'.encode())
d.destroy_process_group()
