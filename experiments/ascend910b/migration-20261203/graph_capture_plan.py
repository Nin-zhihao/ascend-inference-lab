"""Report uniform target buckets separately from the requested target/draft union."""
import argparse,json

def captures(concurrency,mtp):
    if concurrency<1 or mtp<0:raise ValueError('positive concurrency and nonnegative MTP required')
    return [(mtp+1)*n for n in range(1,concurrency+1)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--concurrency',type=int,nargs='+',default=[1,4,8,16]);ap.add_argument('--mtp',type=int,default=2);ap.add_argument('--json',action='store_true');a=ap.parse_args()
    rows=[]
    for c in a.concurrency:
        target=captures(c,a.mtp)
        draft=list(range(1,c+1)) if a.mtp else []
        rows.append(dict(concurrency=c,mtp=a.mtp,target_verify_capture_sizes=target,draft_decode_capture_sizes=draft,capture_sizes=sorted(set(target+draft)),max_cudagraph_capture_size=max(target),observed_capture_and_replay=None))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
