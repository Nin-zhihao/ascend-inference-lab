"""A budget across layers and causal counted hits are correctness properties."""
import numpy as np
from replay_global_rebalance import place,run
s=np.zeros((3,256));s[:,2:4]=4;o=np.array([[0,1]]*3);events=place(o,s,3);assert [(l,e) for l,_,_,e in events]==[(0,2),(0,3),(1,2)] and np.array_equal(s[:,2],[2,2,4]);assert np.array_equal(o,[[2,3],[2,1],[0,1]])
init=np.zeros((1,256),dtype=np.int64);init[:,0]=100;p=np.zeros_like(init);d=p.copy();d[:,3]=8
r=run([d]*65,list(range(65)),p,init,1,'periodic');assert r['cold_cpu_routes']==32*8 and r['decode_swaps']==1 and [e['window'] for e in r['decode_events']]==[32,64] and r['route_hits_on_decode_promotions']==33*8
print('Global budget, visited-layer decay, and forward-only promotion checks passed.')
