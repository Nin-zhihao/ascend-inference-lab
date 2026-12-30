"""从服务计数和计时记录重算 ACL Graph、MTP2 与卸载的联合结果。"""
import json
from pathlib import Path
import re
import sys
from analyze import summarize


def counter(path, name):
    text = path.read_text(encoding='utf8')
    values = re.findall(r'^vllm:' + name + r'_total\{[^}]+\} (\S+)', text, re.M)
    if len(values) != 1:
        raise ValueError((path, name, values))
    return int(float(values[0]))


def phase_stats(folder, phase, mtp):
    def change(name):
        return (counter(folder / f'{phase}-end.txt', name)
                - counter(folder / f'{phase}-0.txt', name))
    stats = {'preemptions': change('num_preemptions')}
    if mtp:
        drafts, tokens, accepted = (change('spec_decode_num_' + name)
                                    for name in ['drafts', 'draft_tokens', 'accepted_tokens'])
        assert tokens == 2 * drafts and 0 <= accepted <= tokens and drafts > 0
        stats.update(drafts=drafts, proposed=tokens, accepted=accepted,
                     acceptance=accepted/tokens, tokens_per_step=1+accepted/drafts)
    return stats


def load(run, length):
    mode = run.name.split('-')[0]
    mtp = 'M' in mode
    folder = run / str(length)
    result = summarize(run, length)
    log = (run / 'server.log').read_text(encoding='utf8', errors='replace')
    cmd = json.loads((run / 'command.json').read_text(encoding='utf8'))[-1]
    result.update(arm=mode, output=length, warm4=(folder / 'warm4.json').exists(),
                  budget_mib=int(re.search(r'--kv-cache-memory-bytes (\d+)', cmd)[1]) // 2**20,
                  capacity=int(re.search(r'NPU KV cache size: ([\d,]+)', log)[1].replace(',', '')),
                  acl_replay='ACL graph replay is active' in log)
    full = {}
    for size, count in re.findall(r'\| (\d+) +\| \1 +\| 0 +\| FULL +\| (\d+) +\|', log):
        full[size] = full.get(size, 0) + int(count)
    result['full_steps_by_rows'] = full
    result['full_c4_steps'] = full.get('12' if mtp else '4', 0)
    config = run / 'mooncake.json'
    if config.exists():
        options = json.loads(config.read_text(encoding='utf8'))
        result['pool'] = options['global_segment_size']
        result['prefetch'] = options['enable_ssd_prefetch']
        result['disk_evicted_keys'] = sum(map(int, re.findall(
            r'Disk watermark eviction removed (\d+) LOCAL_DISK', log)))
    rows = [json.loads(x) for x in (folder / 'requests.jsonl').read_text(encoding='utf8').splitlines()]
    disk = run / 'disk.jsonl'
    if disk.exists():
        result['disk_peak_mib'] = max(json.loads(x)[1] for x in disk.read_text().splitlines()) / 2**20
    for phase in ['first', 'follow']:
        data = [r for r in rows if r['phase'] == phase]
        elapsed = max(r['last'] for r in data) - min(r['start'] for r in data)
        result[phase].update(phase_stats(folder, phase, mtp),
                             output_tok_s=sum(len(r['ids']) for r in data) / elapsed)
    return result

if __name__ == '__main__':
    results = {}
    for run in map(Path, sys.argv[1:]):
        for length in [128, 1024]:
            if not (run / str(length) / 'follow-end.txt').exists():
                continue
            r = load(run, length)
            results.setdefault(run.name, {})[str(length)] = r
            f = r['follow']
            print(run.name, length, r['capacity'], r['full_steps_by_rows'],
                  *(round(f[k], 2) for k in ('ttft','tpot','e2e','queue_ms')),
                  round(r['tok_s'], 2), f['source'], round(r['read_mib'], 2),
                  r['errors'], r['cross_session_codes'], r['first_code_leaks'])
    if not results:
        raise SystemExit('未找到已完成的实验')
    Path('joint-summary.json').write_text(json.dumps(results, indent=2), encoding='utf8')
