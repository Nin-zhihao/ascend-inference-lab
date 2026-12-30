"""核对缓存来源、计算整批和逐请求指标，保留对照间的分歧。"""
import json
import re
import statistics as stats
import subprocess as sp
import sys
import time
from pathlib import Path


def save(file, data):
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def hbm(text):
    m = re.search(r'\|\s*0\s*\|\s*[0-9a-fA-F:]+\.\d+\s*\|.*?(\d+)\s*/\s*65536\s*\|', text)
    return int(m[1]) if m else None


def monitor(folder):
    cid = (folder/'container.txt').read_text().strip()
    docker = ['sudo','-n','docker']
    pid = sp.check_output(docker+['inspect','-f','{{.State.Pid}}',cid],text=True).strip()
    group = next(line[3:] for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if line.startswith('0::'))
    cg = Path('/sys/fs/cgroup')/group.lstrip('/')
    with (folder/'resources.jsonl').open('x') as f:
        while Path(f'/proc/{pid}').exists() and cg.exists():
            start = time.monotonic()
            try:
                sample = {k:int((cg/k).read_text()) for k in ['memory.current','memory.peak','memory.swap.current']}
                mem = dict(x.split() for x in (cg/'memory.stat').read_text().splitlines())
                sample.update(unevictable=int(mem['unevictable']), available_kib=int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1]))
                proc = sp.check_output(docker+['top',cid,'-eo','pid,rss'],text=True,timeout=8)
                sample.update(rss_kib=sum(int(line.split()[1]) for line in proc.splitlines()[1:] if line.strip()),hbm_mib=hbm(sp.check_output(['npu-smi','info'],text=True,timeout=8)),time=time.monotonic())
                print(json.dumps(sample),file=f,flush=True)
            except (OSError,sp.SubprocessError) as exc:
                print(str(exc),flush=True)
            time.sleep(max(.05,2-(time.monotonic()-start)))


def config(folder):
    log=(folder/'startup.log').read_text(errors='replace')
    kv=re.search(r'KV Cache is allocated\. dtype: (\S+), #tokens: (\d+)',log)
    slots=re.search(r'Mamba Cache is allocated\. max_mamba_cache_size: (\d+)',log)
    if not kv or not slots:
        raise ValueError('check pool allocation in startup.log')
    layout=dict(dtype=kv[1],tokens=int(kv[2]),slots=int(slots[1]))
    for k in ('mamba_radix_cache_strategy','disable_overlap_schedule','page_size','mamba_ssm_dtype'):
        m=re.search(r"\b"+k+r"(?:=|': )'?([^', )]+)",log)
        if m:
            layout[k]=m[1]
    save(folder/'layout.json',layout)
    print(layout,flush=True)
    if layout['tokens']!=(131072 if folder.name=='C' else 49152) or layout['slots']!=48 or layout['dtype']!='torch.bfloat16':
        raise ValueError('unexpected KV or GDN layout')
    if folder.name=='B' and not all(x in log for x in ('kernel_ascend','hierarchical Mamba cache','NPU HiCache Mamba state transfer mode')):
        raise ValueError('check HiCache backend in startup.log')
    if folder.name!='A':
        ref=json.loads((folder.parent/'A/layout.json').read_text())
        if layout!={**ref,'tokens':layout['tokens']}:
            raise ValueError('inconsistent scheduling or cache strategies')


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def common(a,b):
    return next((p for p,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def metrics(rows):
    result={'wall_s':max(r['end'] for r in rows)-min(r['start'] for r in rows)}
    for k in ('ttft_ms','e2e_ms','tpot_ms'):
        vals=[r[k] for r in rows]
        result[k]=stats.mean(vals)
        result['median_'+k]=stats.median(vals)
        result['batch_'+k]=[stats.mean(vals[n:n+4]) for n in (0,4,8)]
    return result


def summarize_cell(rows, reference, samples, log, goal):
    if len(rows)!=24 or any(not r['ok'] or r['id']!=i%12 or r['phase']!=('first' if i<12 else 'follow') or len(r['ids'])!=(128 if i<12 else goal) or r['prompt']!=reference[i]['prompt'] for i,r in enumerate(rows)):
        raise ValueError('invalid requests or input mismatch')
    first, follow=rows[:12],rows[12:]
    if any(r['cached'] is None or (r['cached'] and (r['host'] is None or r['device'] is None)) or (r['host'] or 0)+(r['device'] or 0)!=r['cached'] for r in rows):
        raise ValueError('cache counters missing or inconsistent')
    start,end=min(r['start'] for r in rows),max(r['end'] for r in rows)
    active=[s for s in samples if start<=s['time']<=end]
    ids=[r['ids'] for r in rows]
    hits=sum(r['host'] or 0 for r in follow)
    prefix=[common(r['prompt']+r['ids'],f['prompt']) for r,f in zip(first,follow)]
    errors=[r['id'] for r in follow if re.findall(r'(?<!\d)\d{6}(?!\d)', r.get('text','')[:100])[:1]!=[r['key']]]
    leaks=[r['id'] for r in first if r['key'] in r.get('text','')]
    counts=re.findall(r'Decode batch, #running-req: (\d+).*?npu graph: (True|False)',log)
    return dict(first=metrics(first),follow=metrics(follow),wall_s=end-start,output_tokens=sum(map(len,ids)),
                tok_s=sum(map(len,ids))/(end-start),host_requests=sum(bool(r['host']) for r in follow),host_tokens=hits,
                host_fraction=hits/(12*8448),device_tokens=sum(r['device'] or 0 for r in follow),
                cold_hits=sum(r['cached'] for r in first),uncached_input=sum(len(r['prompt'])-r['cached'] for r in follow),
                history_common=prefix,output_common=[common(r['ids'],a['ids']) for r,a in zip(rows,reference)],
                retrieval_errors=errors,first_answer_leaks=leaks,graph_steps=sum(v=='True' for _,v in counts),
                decode_steps=len(counts),c4_steps=sum(n=='4' for n,_ in counts),
                peaks={k:max((s[k] for s in active if s[k] is not None),default=None) for k in ('hbm_mib','memory.current','rss_kib','unevictable','memory.swap.current')})


def summarize(root):
    result={}
    for arm in 'ABC':
        folder=root/arm
        if not (folder/'server.log').exists():
            continue
        samples=records(folder/'resources.jsonl')
        result[arm]={'layout':json.loads((folder/'layout.json').read_text()),
                     'ready_mib':hbm((folder/'ready.txt').read_text()),
                     'container_peak':max(s['memory.peak'] for s in samples)}
        for goal in (128,1024):
            path=f'{goal}.jsonl'
            rows=records(folder/path)
            ref=records(root/'A'/path)
            cell=summarize_cell(rows,ref,samples,(folder/f'{goal}.log').read_text(errors='replace'),goal)
            result[arm][str(goal)]=cell
            print(arm,goal,'host',cell['host_tokens'],'TTFT',cell['follow']['ttft_ms'],'tok/s',cell['tok_s'],'errors',cell['retrieval_errors'])
    if 'B' in result:
        result['comparison']={}
        for n in ('128','1024'):
            a,b=result['A'][n],result['B'][n]
            c=result.get('C',{}).get(n)
            entry=dict(ttft_gain=1-b['follow']['ttft_ms']/a['follow']['ttft_ms'],
                       tpot_cost=b['follow']['tpot_ms']/a['follow']['tpot_ms']-1,
                       e2e_saved_ms=a['follow']['e2e_ms']-b['follow']['e2e_ms'],
                       throughput_gain=b['tok_s']/a['tok_s']-1,
                       avoided_prefill=a['uncached_input']-b['uncached_input'])
            if c and all(x['peaks']['hbm_mib'] for x in (b,c)):
                entry.update(observed_hbm_diff_mib=c['peaks']['hbm_mib']-b['peaks']['hbm_mib'],
                             extra_host_bytes=b['peaks']['memory.current']-c['peaks']['memory.current'],
                             cached_token_diff=c['uncached_input']-b['uncached_input'])
            result['comparison'][n]=entry
    save(root/'summary.json',result)
    if 'B' in result:
        report(root,result)


def chart(path,title,unit,groups):
    colors={'A':'#55728c','B':'#0e8675','C':'#c27722'}
    y=68
    body=[]
    scale=420/max([v for _,bars in groups for v in bars.values() if v is not None]+[.001])
    for label,bars in groups:
        body.append(f'<text x="22" y="{y}" font-weight="bold">{label}</text>')
        for arm,value in bars.items():
            y+=28
            width=scale*(value or 0)
            text=f'{value:.2f}' if value is not None else '缺测'
            body.append(f'<text x="32" y="{y}">{arm}</text><rect x="62" y="{y-14}" width="{width}" height="16" fill="{colors[arm]}"/><text x="{74+width}" y="{y}">{text}</text>')
        y+=38
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{y}" font-family="sans-serif" font-size="15" fill="#142f44"><rect width="100%" height="100%" fill="white"/><text x="20" y="30" font-size="19">{title}（{unit}）</text>'+''.join(body)+'</svg>')


def report(root,result):
    arms=[a for a in 'ABC' if a in result]
    lines=['# 910B4-1 会话缓存恢复实验', '', 'A 使用小显存池，B 增加主存缓存，C 使用大显存池。每档 12 条续问，单轮观察。', '']
    ttft, e2e, memory=[],[],[]
    for n in ('128','1024'):
        cells={a:result[a][n] for a in arms}
        comp=result['comparison'][n]
        lines.extend([f'## 续问输出 {n} token','',
                      '| 组 | 首轮 TTFT ms | 续问 TTFT ms | 续问 TPOT ms | 续问 E2E ms | 整轮 tok/s | 主存命中条数 | 主存 token | 显存 token | 需处理输入 token |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for a,c in cells.items():
            v=c['follow']
            lines.append(f"| {a} | {c['first']['ttft_ms']:.1f} | {v['ttft_ms']:.1f} | {v['tpot_ms']:.2f} | {v['e2e_ms']:.1f} | {c['tok_s']:.2f} | {c['host_requests']} | {c['host_tokens']} | {c['device_tokens']} | {c['uncached_input']} |")
        lines.extend(['',f"B 相对 A 的续问首字降幅为 {comp['ttft_gain']:.1%}，TPOT 增幅为 {comp['tpot_cost']:.1%}，完整回答平均节省 {comp['e2e_saved_ms']:.1f} ms，整轮吞吐变化 {comp['throughput_gain']:+.1%}。",''])
        for a,c in cells.items():
            lines.append(f"- {a} 组检索未通过的会话为 {c['retrieval_errors']}，首轮泄露答案的会话为 {c['first_answer_leaks']}，实际四并发解码 {c['c4_steps']} 步，图重放 {c['graph_steps']}/{c['decode_steps']} 步。")
        if not cells['B']['host_tokens'] or comp['avoided_prefill']<=0:
            lines.append('无有效主存回读证据，不能将变化归因于卸载。')
        if any(c['retrieval_errors'] or c['first_answer_leaks'] or not c['c4_steps'] or not c['graph_steps'] or c['cold_hits'] for c in cells.values()):
            lines.append('存在检索、并发、图模式或冷启动异常，以上数据仅供排查。')
        if 'observed_hbm_diff_mib' in comp:
            lines.append(f"C 比 B 多占用 {comp['observed_hbm_diff_mib']} MiB 采样峰值显存，B 比 C 多复用 {comp['cached_token_diff']} 个 token。复用量及延迟不等时仅报告差异。")
        lines.append('')
        for phase,label in [('first','首次'),('follow','续问')]:
            ttft.append((n+' · '+label,{a:c[phase]['ttft_ms'] for a,c in cells.items()}))
        e2e.append((n+' token',{a:c['follow']['e2e_ms'] for a,c in cells.items()}))
        for key,label,k in [('hbm_mib','整卡显存',1024),('memory.current','容器主存',2**30)]:
            memory.append((n+' · '+label,{a:(c['peaks'][key]/k if c['peaks'][key] is not None else None) for a,c in cells.items()}))
    chart(root/'ttft.svg','平均首字等待','ms',ttft)
    chart(root/'e2e.svg','平均续问完成时间','ms',e2e)
    chart(root/'memory.svg','运行期采样峰值','GiB',memory)
    lines.extend(['![首字](ttft.svg)','![续问](e2e.svg)','![资源](memory.svg)'])
    (root/'REPORT.md').write_text(chr(10).join(lines)+chr(10))


def eligible(result):
    return any(result['B'][n]['host_tokens']>0 and result['comparison'][n]['avoided_prefill']>0 for n in ('128','1024')) and all(
        not result[arm][n]['retrieval_errors'] and not result[arm][n]['first_answer_leaks'] for arm in 'AB' for n in ('128','1024'))


if __name__=='__main__':
    action, path=sys.argv[1:]
    if action=='eligible':
        sys.exit(0 if eligible(json.loads((Path(path)/'summary.json').read_text())) else 1)
    {'config':config,'monitor':monitor,'summarize':summarize}[action](Path(path))
