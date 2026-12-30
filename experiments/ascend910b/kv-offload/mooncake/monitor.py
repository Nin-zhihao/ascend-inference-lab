import subprocess as sp,time,sys,json,re
from pathlib import Path
out=Path(sys.argv[1]);cid=sys.argv[2];docker=['sudo','-n','docker']
pid=sp.check_output(docker+['inspect','-f','{{.State.Pid}}',cid],text=True).strip()
cg=Path('/sys/fs/cgroup')/Path(f'/proc/{pid}/cgroup').read_text().split('0::')[1].strip().lstrip('/')
with (out/'resources.jsonl').open('x') as f:
    cell=json.loads((out/'cell.json').read_text()) if (out/'cell.json').exists() else None
    disk_root=out.parents[2]/'ssd' if cell else out.parent.parent/'ssd'
    for step in range(21600 if cell else 3600):
        if not cg.exists() or not Path('/proc/'+pid).exists():sys.exit(1)
        h=sp.check_output(['npu-smi','info'],text=True)
        r={k:int((cg/k).read_text()) for k in ['memory.current','memory.peak','memory.swap.current']};r.update(time=time.monotonic(),io=(cg/'io.stat').read_text(),nvme=Path('/sys/block/nvme0n1/stat').read_text(),hbm=int(re.search(r'(\d+)\s*/\s*65536',h)[1]))
        if cell:
            # 仅保护本机的矩阵单元，不修改设备温控配置。
            status=re.search(r'\|\s*0\s+910B4-1\s*\|\s*(\w+)\s*\|\s*[\d.]+\s+(\d+)\s+',h)
            if not status:raise RuntimeError('无法判定 910B4-1 健康状态')
            r.update(health=status[1],temperature_c=int(status[2]))
            if r['health']!='OK' or r['temperature_c']>=100:
                (out/'health-stop.txt').write_text(h)
                raise RuntimeError('板卡告警或达到本次实验的 100°C 保护线')
            fields=dict(x.split() for x in (cg/'memory.stat').read_text().splitlines())
            r['host_cpu']=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
            r['container_us']=int(dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])
            r.update(anon=int(fields['anon']),file=int(fields['file']))
        print(json.dumps(r),file=f,flush=True)
        if (out/'finish').exists():break
        if step%2==0 and out.name.split('-')[0] in ('GS','GMS'):
            sample=sp.run(docker+['exec',cid,'du','-sB1','/kv'],capture_output=True,text=True)
            if sample.returncode==0:
                size=int(sample.stdout.split()[0])
                with (out/'disk.jsonl').open('a') as disk:print(json.dumps([time.monotonic(),size]),file=disk)
                if size>(cell['ssd_bytes']+128*2**20 if cell else 2900*2**20):raise RuntimeError('临时缓存超出预留空间')
        if step%5==0 and disk_root.exists():
            used=int(sp.check_output(['sudo','-n','du','-sB1',disk_root]).split()[0])
            if used+(cell or {}).get('ssd_bytes',0)>=(128 if cell else 32)*2**30:raise RuntimeError('磁盘上限')
        time.sleep(2)
