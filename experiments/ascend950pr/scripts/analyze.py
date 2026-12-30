import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path
from monitor import BASE, CFG

METRICS = ['output_tps','total_tps','user_tps','ttft_p50_ms','ttft_p95_ms','tpot_p50_ms','kv_peak_pct','pass_pct']


def valid(r,j):
    return (r.get('success') and not r.get('error') and r.get('inputs') == j['length']
            and r.get('outputs') == j['output'] and 0 < r['ttft'] < r['end']-r['start']) is True


def read(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):
                    yield json.loads(line)


def summarize(events, samples, j):
    rows = [r for r in events if r['kind']=='result']
    good = [r for r in rows if valid(r,j)]
    attempted=sum(e['kind']=='start' for e in events) or len(rows)
    result = dict(planned=j['n'],attempted=attempted,returned=len(rows),valid=len(good),
                  unresolved=attempted-len(rows),unsent=j['n']-attempted,
                  timeouts=sum('timeout' in str(r.get('error','')).lower() for r in rows))
    if not rows:
        return result
    wall = max(r['end'] for r in rows)-min(r['start'] for r in rows)
    result.update(wall_s=wall,pass_pct=100*len(good)/attempted)
    if not good:
        return result
    speed = len(good)/wall
    result.update(req_s=speed, output_tps=speed*j['output'],per_card_tps=speed*j['output']/4,
                  total_tps=speed*(j['length']+j['output']))
    e2e = [r['end']-r['start'] for r in good]
    ttft = [r['ttft'] for r in good]
    tpot = [(e-t)*1000/(j['output']-1) for e,t in zip(e2e,ttft)]
    result['user_tps'] = st.median(1000/x for x in tpot)
    itl = [1000*x for r in good if len(r['itl'])==j['output']-1 for x in r['itl']]
    for name,unit,vals in [('ttft','ms',[v*1000 for v in ttft]),('tpot','ms',tpot),('e2e','s',e2e),('itl','ms',itl)]:
        if vals:
            result[name+'_p50_'+unit]=st.median(vals)
            result[name+'_p95_'+unit]=st.quantiles(vals,n=100,method='inclusive')[94] if len(vals)>1 else vals[0]
    times = [r['time'] for r in events if r['kind']=='start']
    active = [s for s in samples if times and min(times)<=s['time']<=max(r['time'] for r in rows)]
    if active:
        result['watts']=st.mean(sum(c['watts'] for c in s['cards'].values()) for s in active)
        for field in ('num_requests_running','num_requests_waiting','kv_cache_usage_perc'):
            if field in active[0]:
                peak=max(s[field] for s in active)
                if field=='kv_cache_usage_perc':
                    result['kv_peak_pct']=100*peak
                else:
                    result[field+'_peak']=peak
        for card in '0123':
            for field in ('util','temp','watts','hbm'):
                vals=[s['cards'][card][field] for s in active]
                result[f'npu{card}_{field}_peak']=max(vals)
                result[f'npu{card}_{field}_mean']=st.mean(vals)
    for field in ('cpu','rss_kib'):
        vals=[e[field] for e in events if e['kind']=='client']
        if vals:
            result[field+'_peak']=max(vals)
    if samples:
        for field in ('num_preemptions_total','prefix_cache_hits_total','prefix_cache_queries_total'):
            if field in samples[0] and field in samples[-1]:
                result[field+'_delta']=samples[-1][field]-samples[0][field]
    return result


def results(folder,records):
    data={}
    for key,row in records['cases'].items():
        j=row['job']
        d=data[key]=dict(case=key,k=j['length']//1024,c=j['c'],status=row['status'],reason=row.get('reason',''))
        if 'file' in row:
            file=row['file']+'.jsonl'
            events=list(read(folder/'raw'/file))
            samples=list(read(folder/'monitoring'/file))
            d.update(summarize(events,samples,j))
            ids=set(range(j['n']))
            starts=[e['index'] for e in events if e['kind']=='start']
            ends=[e for e in events if e['kind']=='result']
            # 采样时间戳在 npu-smi 和 HTTP 抓取前记录，结束边界还需核对服务端计数。
            if samples and ends:
                d['last_sample_lag_s']=max(e['time'] for e in ends)-samples[-1]['time']
                d['counter_delta']=samples[-1]['request_success_total']-samples[0]['request_success_total']
                d['max_sample_gap_s']=max((b['time']-a['time'] for a,b in zip(samples,samples[1:])),default=0)
            complete=(len(starts)==len(ends)==d['valid']==j['n'] and set(starts)==ids=={e['index'] for e in ends}
                      and all(e['seed']==j['seed']+e['index'] for e in ends) and samples
                      and samples[0]['time']<=events[0]['time'] and d['last_sample_lag_s']<=1
                      and d['counter_delta']==j['n'] and not samples[-1]['num_requests_running'] and not samples[-1]['num_requests_waiting']
                      and all(set(s['cards'])==set('0123') for s in samples) and any(e['kind']=='done' for e in events))
            if row['status']=='PASSED' and not complete:
                d['status']='INVALID'
                d['reason']='原始数据或监控覆盖校验失败'
            if d['status']!='PASSED':
                for field in list(d):
                    if field.endswith(('_tps','_ms','_s')) and field!='wall_s':
                        del d[field]
            d['raw']=f'raw/{file}'
            d['monitor']=f'monitoring/{file}'
    for key,d in data.items():
        base=data[key[0]+'01']
        if d['status']==base['status']=='PASSED' and '-r' not in key:
            d['speedup']=d['output_tps']/base['output_tps']
            d['efficiency']=d['speedup']/d['c']
    return data


def groups(data):
    for letter in 'ABCDEFGH':
        yield [d for k,d in data.items() if k.startswith(letter) and '-' not in k and d['status']=='PASSED']


def repeats(folder,records):
    data=results(folder,records)
    order=[]
    for group in groups(data):
        if not group:
            continue
        peak=max(group,key=lambda d:d['output_tps'])['c']
        for d in group:
            if d['c'] in (peak/2,peak,peak*2):
                key=d['case']
                items=[key+'-r'+str(n) for n in range(1,6)]
                values=[data[k]['output_tps'] for k in items[:3] if data.get(k,{}).get('status')=='PASSED']
                order.extend(items if len(values)==3 and st.stdev(values)/st.mean(values)>.05 else items[:3])
    return order


def plots(folder,grids,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def finish(name):
        plt.tight_layout()
        plt.savefig(folder/(name+'.png'),dpi=140)
        plt.close()
    for name,grid in grids.items():
        fig,ax=plt.subplots(figsize=(10,6))
        image=ax.imshow(grid,aspect='auto',cmap='YlGnBu')
        fig.colorbar(image)
        ax.set_xticks(range(7),CFG['concurrency'])
        ax.set_yticks(range(8),CFG['inputs_k'])
        ax.set(xlabel='Concurrency',ylabel='Input (K)',title=name)
        for i,row in enumerate(grid):
            for n,x in enumerate(row):
                ax.text(n,i,f'{x:.2f}' if math.isfinite(x) else 'N/A',ha='center',va='center',color='white' if math.isfinite(x) and image.norm(x)>.6 else 'black')
        finish(name)
    for x,y in [('c','output_tps'),('k','user_tps'),('k','ttft_p50_ms'),('k','tpot_p50_ms'),('c','efficiency'),('watts','output_tps')]:
        label='c' if x=='k' else 'k'
        for val in CFG['concurrency' if label=='c' else 'inputs_k']:
            points=[d for k,d in data.items() if '-' not in k and d['status']=='PASSED' and d[label]==val and x in d and y in d]
            if points:
                plt.plot([d[x] for d in points],[d[y] for d in points], 'o' if x=='watts' else 'o-',label=label+'='+str(val))
        if x!='watts':
            plt.xscale('log',base=2)
        plt.xlabel({'k':'Input (K)','c':'Concurrency','watts':'4 NPU power (W)'}[x])
        plt.ylabel(y)
        if plt.gca().lines:
            plt.legend(fontsize=8)
        finish(x+'_'+y)


def observations(data,folder):
    meta=json.loads((folder/'baseline_metadata.json').read_text())['frozen']
    args=meta['args']
    def option(flag):
        return args[args.index(flag)+1] if flag in args else 'N/A'
    done=[d for k,d in data.items() if '-' not in k and d['status']=='PASSED']
    lines=['## 实测摘要','',f"首轮通过 {len(done)}/56，达标请求 {sum(d['valid'] for d in done)}/3104（通过场景）。未测点不参与排名。",
           f"模型 `{meta['model']['root']}`，{meta['cann']}，vLLM {meta['versions']['vllm']}，vLLM-Ascend {meta['versions']['vllm-ascend']}。",
           f"TP={option('--tensor-parallel-size')}，调度序列上限 {option('--max-num-seqs')}，每批 Token 预算 {option('--max-num-batched-tokens')}，推测解码 `{option('--speculative-config')}`。",
           '客户端并发是最大在途请求数。高于调度上限时须结合等待队列解释延迟。合成输入不代表真实业务的推测命中率。','']
    if done:
        p=max(done,key=lambda d:d['output_tps'])
        lines.append(f"已测最高四卡输出吞吐 {p['output_tps']:.2f} tok/s（{p['case']}），对应单用户中位 {p['user_tps']:.2f} tok/s，首 Token 中位 {p['ttft_p50_ms']:.1f} ms。")
    lines+=['','## 长上下文单并发','', '|输入 K|TTFT P50 ms|TTFT P95 ms|TPOT P50 ms|生成 tok/s|相对 1K 速度|KV 峰值 %|','|---|---|---|---|---|---|---|']
    for d in done:
        if d['c']!=1:
            continue
        ref=data['A01'].get('user_tps') if data['A01']['status']=='PASSED' else None
        rel=format(d['user_tps']/ref,'.1%') if ref else 'N/A'
        kv=round(d['kv_peak_pct'],2) if 'kv_peak_pct' in d else 'N/A'
        lines.append(f"|{d['k']}|{d['ttft_p50_ms']:.2f}|{d['ttft_p95_ms']:.2f}|{d['tpot_p50_ms']:.3f}|{d['user_tps']:.2f}|{rel}|{kv}|")
    if all(data[x]['status']=='PASSED' for x in ('A01','H01')):
        a,b=data['A01'],data['H01']
        lines+=['',f"从 1K 到 256K，单并发首 Token 中位耗时变为 {b['ttft_p50_ms']/a['ttft_p50_ms']:.2f} 倍，逐 Token 耗时变为 {b['tpot_p50_ms']/a['tpot_p50_ms']:.2f} 倍。"]
    lines+=['','## 并发扩展','', '|场景|输入 K|并发|输出 tok/s|单用户 tok/s|TTFT P50 ms|TPOT P50 ms|扩展效率|等待峰值|平均功耗 W|','|---|---|---|---|---|---|---|---|---|---|']
    for d in done:
        eff=format(d['efficiency'],'.1%') if 'efficiency' in d else 'N/A'
        power=round(d['watts']) if 'watts' in d else 'N/A'
        lines.append(f"|{d['case']}|{d['k']}|{d['c']}|{d['output_tps']:.1f}|{d['user_tps']:.1f}|{d['ttft_p50_ms']:.1f}|{d['tpot_p50_ms']:.3f}|{eff}|{d.get('num_requests_waiting_peak','N/A')}|{power}|")
    return lines+['','## 容量与吞吐拐点','']


def evidence(data,records,folder):
    lines=['','## 失败现场与覆盖范围','']
    for k,d in data.items():
        if d['status'] in ('FAILED','INVALID') and 'attempted' in d:
            lines.append(f"- {k}：计划 {d['planned']}，已发 {d['attempted']}，达标 {d['valid']}，超时记录 {d['timeouts']}，中断时无终态 {d['unresolved']}，未发 {d['unsent']}。不报告整场吞吐。[请求记录]({d['raw']}) · [监控]({d['monitor']})")
            if d['timeouts']:
                lines.append(f"  单请求达到 1,800 秒上限，等待峰值 {d.get('num_requests_waiting_peak','N/A')}，KV 峰值 {d.get('kv_peak_pct',float('nan')):.1f}%，抢占增量 {d.get('num_preemptions_total_delta','N/A')}。超时不等于显存不足。")
    deferred=records.get('deferred',{})
    if deferred:
        lines+=['','窗口不足，以下复测未完成：'+ '、'.join(f"{k}（从第 {d['next_round']} 轮起）" for k,d in deferred.items())+'。']
    lines+=['','## 延迟与容量判断','']
    for group in groups(data):
        by_c={d['c']:d for d in group}
        if 8 not in by_c or max(by_c)<=8:
            continue
        a,b=by_c[8],by_c[max(by_c)]
        lines.append(f"- {a['k']}K：C8 已达本行峰值 {a['output_tps']/max(d['output_tps'] for d in group):.1%}。从 C8 到 C{b['c']}，吞吐变化 {b['output_tps']/a['output_tps']-1:+.1%}，首 Token 中位延迟从 {a['ttft_p50_ms']/1000:.3f} 秒变为 {b['ttft_p50_ms']/1000:.3f} 秒。")
    lines+=['','建议以 C8 为下一轮调度对照点，保持同一批输入和缓存策略，对比调度序列上限与图捕获上限同步调整时的等待队列。不能将排队开销直接归为计算开销。对长输入另测分块预填充预算，并同时追踪逐 Token 耗时和推测接受率。尚未做算子级定位。',
            '','## 复现与统计口径','',
            '从 scripts 目录运行 `python analyze.py --run-id '+folder.name+'`（绘图需要 matplotlib）。逐场原始数据和采样路径见 [首轮 CSV](summary.csv) 与 [复测 CSV](retest.csv)。环境及参数见 [快照](baseline_metadata.json)，全部尝试见 [执行清单](manifest.json)。',
            '','发压端使用容器中 vLLM Benchmark Serving 的流式 completions 请求函数，输入为独立随机 Token ID，固定输出 1024，按 usage 校验。首轮每格 max(8,3C)，复测 max(100,3C)。预热不计入。首轮和复测结果不合并。',
            '','端到端时间取客户端发起至流式请求结束，TTFT 取 vLLM 请求函数的首个 choices 块；TPOT 为 (E2E − TTFT) / 1023。单用户速度对逐请求倒数取中位数。流块数与 Token 数不一致时不将流块间隔当成 ITL。有效吞吐按整场墙钟时间计算。资源数据为约 1 秒间隔采样，不代表瞬时最大值。',
            '','当某档存在失败点时，峰值和拐点仅在有效场景中计算。最大通过并发不是生产容量承诺。']
    return lines


def report(folder,draw=False):
    records=json.loads((folder/'manifest.json').read_text())
    data=results(folder,records)
    out=folder/'figures'
    cols=list(dict.fromkeys(k for d in data.values() for k in d))
    for repeat,name in [(False,'summary'),(True,'retest')]:
        with (folder/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,cols,restval='N/A')
            writer.writeheader()
            writer.writerows(d for k,d in data.items() if ('-' in k)==repeat)
    grids={}
    for name in METRICS:
        grid=grids[name]=[]
        with (out/(name+'.csv')).open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['input_k']+CFG['concurrency'])
            for i,k in enumerate(CFG['inputs_k']):
                row=[data[f'{chr(65+i)}{c:02}'] for c in CFG['concurrency']]
                vals=[d.get(name,math.nan) if d['status']=='PASSED' else math.nan for d in row]
                grid.append(vals)
                writer.writerow([k]+[v if math.isfinite(v) else 'N/A' for v in vals])
    lines=['# 950PR / DSpark TP4 '+folder.name,'','环境及配置见 baseline_metadata.json。按 manifest.json 中的 order、各用例种子和配置复现。仅统计通过点，未测不代表零。',
           '','|输入 K|C1 tok/s|四卡峰值 tok/s|单卡折算|峰值 C|95% 拐点|最大通过 C|观察|','|---|---|---|---|---|---|---|---|']
    for k,g in zip(CFG['inputs_k'],groups(data)):
        if not g:
            lines.append(f'|{k}|N/A|N/A|N/A|N/A|N/A|N/A|无有效数据|')
            continue
        p=max(g,key=lambda x:x['output_tps'])
        knee=min(d['c'] for d in g if d['output_tps']>=.95*p['output_tps'])
        c1=round(g[0]['user_tps'],2) if g[0]['c']==1 else 'N/A'
        q=max((d['num_requests_waiting_peak'] for d in g if 'num_requests_waiting_peak' in d),default='N/A')
        lines.append(f"|{k}|{c1}|{p['output_tps']:.2f}|{p['per_card_tps']:.2f}|{p['c']}|{knee}|{max(d['c'] for d in g)}|通过 {len(g)}/7，等待峰值 {q}|")
    lines+=['','## 复测（吞吐中位数及样本变异系数）','']
    for key in list(records['cases']):
        vals=[d['output_tps'] for n,d in data.items() if n.startswith(key+'-r') and d['status']=='PASSED']
        if len(vals)>=2:
            lines.append(f"- {key}: {'、'.join(format(v,'.2f') for v in vals)} tok/s，中位 {st.median(vals):.2f} tok/s，CV {st.stdev(vals)/st.mean(vals):.2%}")
    lines+=['','## 未通过或未测','']+[f"- {k}: {d['status']} {d['reason']}" for k,d in data.items() if d['status']!='PASSED']
    lines+=['','单卡数据为四卡吞吐除以四，不是单卡实测。TTFT 包含排队，不能直接归因于 Prefill。对比 C1 的 TTFT、TPOT 和高并发等待队列，再决定是否分析 Prefill、Decode 或 KV 缓存。小样本 P95 仅供观察。']
    lines[4:4]=observations(data,folder)
    lines+=evidence(data,records,folder)
    if draw:
        lines+=['','## 图表','']+[f'![{name}](figures/{name}.png)' for name in METRICS+['c_output_tps','k_user_tps','k_ttft_p50_ms','k_tpot_p50_ms','c_efficiency','watts_output_tps']]
    (folder/'report.md').write_text('\n'.join(lines),encoding='utf8')
    if draw:
        plots(out,grids,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',required=True)
    report(BASE/'results'/parser.parse_args().run_id,True)
