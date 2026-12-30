"""Bind speculative worker records to returned tokens using sequence positions and public counters."""
def reconcile(events, output, meta):
    n=meta['spec_verify_ct'];prompt=meta['prompt_tokens'];goal=meta['completion_tokens']
    assert goal==len(output) and n>0 and meta['spec_num_proposed_drafts']==2*n
    pairs=[]
    for i,e in enumerate(events[:-1]):
        if e['kind']=='verify' and events[i+1]['kind']=='state-update':pairs.append((e,events[i+1]))
    matches=[]
    for begin,(first,_) in enumerate(pairs):
        if first['seq']!=[prompt] or begin+n>len(pairs):continue
        selected=pairs[begin:begin+n]; expected=prompt; emitted=[output[0]]; origins=[None];accepted=0
        for step,state in selected:
            correct=step['correct'][0]; count=1+correct
            if not (step['seq']==[expected] and 0<=correct<=2 and state['accept_lens']==[count] and len(step['target_ids'])==3):break
            idx=step['accepted_indices'][0][:count]
            if any(not 0<=k<len(step['predicted']) for k in idx):break
            for k in idx:
                emitted.append(step['predicted'][k]);origins.append((step,k))
            expected+=count;accepted+=correct
        else:
            if accepted==meta['spec_num_correct_drafts'] and emitted[:goal]==output and goal<=len(emitted)<=goal+2:
                matches.append((selected,origins))
    if len(matches)!=1:raise ValueError(f'Expected one sequence/metadata-matched verification chain, found {len(matches)}')
    return matches[0]

def divergence(output, oracle, depth, origins):
    i=next((i for i,t in enumerate(output) if t!=oracle[depth+i]),None)
    if i is None:return None
    origin=origins[i];v=dict(position=depth+i+1,emitted=output[i],baseline=oracle[depth+i])
    if origin is not None:
        step,k=origin;v.update(seq=step['seq'],verify_row=k,top2=step['target_ids'][k],scores=step['scores'][k],correct=step['correct'][0],accepted_indices=step['accepted_indices'][0],candidates=step['candidates'][0])
    return v
