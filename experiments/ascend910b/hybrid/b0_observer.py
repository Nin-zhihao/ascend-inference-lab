"""Read-only SGLang eager evidence hooks for the frozen 910B B0 run."""
import json
import os
from pathlib import Path

import torch
import torch_npu

FIELDS = ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale',
          'w13_scale_bias', 'w2_scale_bias')


def logits(config):
    root = Path(config['root'])
    step = 0

    def save(module, args, output):
        nonlocal step
        marker = root / 'capture-logits'
        batch_marker = root / 'batch-probe'
        if batch_marker.exists() and output.next_token_logits is not None:
            mode = getattr(getattr(args[3], 'forward_mode', None), 'name', 'unknown')
            with (root / 'batch-observed.jsonl').open('a') as handle:
                handle.write(json.dumps({'requested': batch_marker.read_text().strip(),
                                         'mode': mode, 'rows': output.next_token_logits.shape[0]}) + '\n')
        if not marker.exists():
            return
        if output.next_token_logits is None:
            raise ValueError('Frozen request did not produce logits')
        torch.save(output.next_token_logits.detach().cpu(), root / f'logits-{step:03d}.pt')
        step += 1

    return save


def experts(config):
    path = Path(config['root']) / f'experts-{os.getpid()}.jsonl'
    seen = set()

    def save(module, args, output):
        if id(module) in seen or not hasattr(module, 'w13_scheme'):
            return
        seen.add(id(module))
        record = {'layer': getattr(module, 'layer_id', None),
                  'scheme': type(module.w13_scheme).__name__, 'fields': {}}
        for name in FIELDS:
            tensor = getattr(module, name, None)
            if tensor is None:
                continue
            record['fields'][name] = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
                                      'format': torch_npu.get_npu_format(tensor),
                                      'storage_bytes': tensor.untyped_storage().nbytes()}
        with path.open('a') as handle:
            handle.write(json.dumps(record)+'\n')

    return save
