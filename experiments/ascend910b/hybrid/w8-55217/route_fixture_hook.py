"""Capture routes/activations only while the driver explicitly marks a frozen batch."""
import json,os
from pathlib import Path
import torch

def destination(root):
    for folder in (root,root/'rebalance'):
        mark=folder/'active-batch'
        if mark.exists():return folder, mark.read_text().strip()
    return None,None

def route(config):
    root=Path(config['root']);steps={}
    def save(module,args,output):
        folder,batch=destination(root)
        if batch is None or not hasattr(module,'w13_scheme'):return
        layer=module.layer_id;k=(folder,batch,layer);step=steps.get(k,0);steps[k]=step+1;x,top=args[:2];item=dict(batch=batch,layer=layer,step=step,ids=top.topk_ids.detach().cpu(),weights=top.topk_weights.detach().cpu())
        if folder==root and layer in (0,10,20,30,39) and len(x)<=16:item.update(x=x.detach().cpu(),output=output.detach().cpu())
        torch.save(item,folder/f'{batch}.l{layer:02}.s{step:03}.pt')
    return save

def mode(config):
    root=Path(config['root']);steps={}
    def save(module,args,output):
        folder,batch=destination(root)
        if batch is None:return
        key=(folder,batch);step=steps.get(key,0);steps[key]=step+1
        with (folder/'actual-steps.jsonl').open('a') as f:f.write(json.dumps(dict(batch=batch,step=step,mode=args[3].forward_mode.name,rows=output.next_token_logits.shape[0]))+'\n')
    return save
