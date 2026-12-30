"""Excerpt host CPU, cgroup and board samples from the interior of two completed G4 cells."""
import datetime,json,re,statistics,sys
from pathlib import Path


def stamp(s):return datetime.datetime.fromisoformat(s.replace(',','.')).timestamp()

def analyze(r,c):
    log=(r/f'cells/8192-1024-c{c}/server-window.log').read_text();times=re.findall(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (?:Decode|Prefill) batch,',log,re.M);assert times
    # Logger seconds are truncated, so drop at least one second at both boundaries.
    low=stamp(times[0]+'+00:00')+1;hi=stamp(times[-1]+'+00:00');assert hi>low
    cpu=[v for s in (r/'host-cpu-intervals.jsonl').read_bytes().splitlines() if (v:=json.loads(s))['start']>=low and v['end']<=hi];assert len(cpu)>10;tot=sum(v['span_s'] for v in cpu);assert tot/(hi-low)>.90
    weight=lambda fn:sum(fn(v)*v['span_s'] for v in cpu)/tot
    cg=[v for s in (r/'cgroup.jsonl').read_text().splitlines() if low<=(v:=json.loads(s))['time']<=hi];assert cg and all(v['memory.swap.current']==0 for v in cg)
    # Sample timestamp is the start of the Docker+board collection. Exclude any last
    # block whose next sample is outside the window, hence the measurement is enclosed.
    text=(r/'memory-samples.txt').read_text();pat=re.compile(r'^(\d{4}-\d\d-\d\dT\S+)$',re.M);markers=list(pat.finditer(text));board=[]
    for a,b in zip(markers,markers[1:]):
        if not low<=stamp(a[1])<stamp(b[1])<=hi:continue
        read=re.search(r'0000:01:00\.0.*?(\d+)\s*/\s*65536',text[a.end():b.start()]);assert read;board.append(int(read[1]))
    assert board;per_process=[next(x for x in v['top_external'] if x['pid']==1869) for v in cpu];assert len({(v['start_ticks'],v['cgroup']) for v in per_process})==1
    return dict(observed_seconds=hi-low,cpu_intervals=len(cpu),host_coverage=tot/(hi-low),mean_host_busy=weight(lambda v:v['busy']['cpu']),external_logical_cores=sum(p['cores']*v['span_s'] for p,v in zip(per_process,cpu))/tot,cgroup_samples=len(cg),no_swap=True,minimum_host_available_gib=min(v['host_available_kib'] for v in cg)/2**20,board_samples=len(board),board_peak_mib=max(board),board_median_mib=statistics.median(board))

if __name__=='__main__':
 r=Path(sys.argv[1]);print(json.dumps(dict(run=r.name,cells={c:analyze(r,c) for c in (8,12)},scope='Intervals fully inside each completed service-log window, one frozen process. Host contention and board HBM observations do not determine NPU kernel costs.'),indent=2))
