"""Check farthest-next-use against exact dynamic programming on small batch traces."""
from itertools import combinations,product
import unittest
from replay_paging_ceiling import offline

class CeilingTest(unittest.TestCase):
    def test_exact_cost_for_all_small_batched_routes(self):
        universe=set(range(4));k=2;requests=list(combinations(universe,1))+list(combinations(universe,2));starts=[(),(0,),(1,3)]
        for start in starts:
            for seq in product(requests,repeat=3):
                dp={frozenset(start):0}
                for want in map(set,seq):
                    new={}
                    for prev,cost in dp.items():
                        # Keep as many unrequested residents as fit; loading extras is disallowed.
                        keep=prev-want;size=min(len(keep),k-len(want));extra=cost+len(want-prev)
                        for rem in combinations(keep,size):
                            state=frozenset(want.union(rem));new[state]=min(extra,new.get(state,extra))
                    dp=new
                self.assertEqual(sum(offline(seq,start,k)),min(dp.values()),(seq,start))

if __name__=='__main__':unittest.main()
