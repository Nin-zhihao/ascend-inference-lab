"""Ordered eager admission for TP1 W8 paging. One consumer stream per layer."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Wave:
    routes: tuple
    experts: tuple


def split_waves(ids,capacity,expert_count):
    if capacity<=0:raise ValueError('no slots')
    waves=[]; indices=[];seen={}
    for i,e in enumerate(ids):
        if e==-1:continue
        if not 0<=e<expert_count:raise ValueError(f'bad expert {e}')
        if e not in seen and len(seen)==capacity:
            waves.append(Wave(tuple(indices),tuple(seen)));indices=[];seen={}
        indices.append(i);seen[e]=None
    if indices:waves.append(Wave(tuple(indices),tuple(seen)))
    return waves


class EagerSlots:
    """Publish a slot only after all six fields finish; reject old leases on errors."""
    def __init__(self,capacity):
        self.owners=[None]*capacity;self.generations=[0]*capacity;self.epoch=0;self.ages=[0]*capacity

    def acquire(self,experts,copy_one,finish):
        self.validate({})
        wanted=set(experts)
        if len(wanted)!=len(experts) or len(wanted)>len(self.owners): raise ValueError('bad wave')
        self.epoch+=1;ready={e:i for i,e in enumerate(self.owners) if e in wanted}
        pending=[]
        for e in experts:
            if e in ready:continue
            v=min((i for i in range(len(self.owners)) if self.owners[i] not in wanted and all(i!=j for j,_ in pending)),key=lambda i:(self.owners[i] is not None,self.ages[i],i))
            self.owners[v]=None;self.generations[v]+=1;pending.append((v,e))
        try:
            for v,e in pending:
                for field in range(6):copy_one(field,e,v)
            if pending:finish()
        except BaseException:
            # Never reuse the failed instance; its owner must drain pending device work.
            # If synchronization itself fails the owner must discard the whole executor.
            self.poisoned=True
            raise
        for v,e in pending:self.owners[v]=e;ready[e]=v
        for v in ready.values():self.ages[v]=self.epoch
        return {e:(v,self.generations[v]) for e,v in ready.items()}

    def install_at(self, assignments, copy_one, finish):
        """Publish the fixed physical placement used by a globally sorted GMM wave."""
        self.validate({})
        pairs=list(assignments.items());targets=set(assignments.values())
        if len(targets)!=len(pairs) or any(not 0<=v<len(self.owners) or e<0 for e,v in pairs):
            raise ValueError('invalid fixed placement')
        self.epoch+=1
        pending=[(e,v) for e,v in pairs if self.owners[v]!=e]
        moved={e for e,_ in pending};writes={v for _,v in pending}
        # A move can leave another copy on the board. Invalidate its old logical
        # lease along with every destination before publishing any replacements.
        for v,owner in enumerate(self.owners):
            if v in writes or owner in moved:
                self.owners[v]=None;self.generations[v]+=1
        try:
            for e,v in pending:
                for field in range(6):copy_one(field,e,v)
            if pending:finish()
        except BaseException:
            self.poisoned=True
            raise
        for e,v in pairs:self.owners[v]=e;self.ages[v]=self.epoch
        return {e:(v,self.generations[v]) for e,v in pairs}

    def validate(self,leases):
        if getattr(self,'poisoned',False):raise RuntimeError('discard failed layer executor')
        for e,(v,g) in leases.items():
            if self.owners[v]!=e or self.generations[v]!=g:raise RuntimeError('stale expert slot')
