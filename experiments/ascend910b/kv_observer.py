"""Read-only worker extension: inspect allocations through the supported RPC API."""
import dataclasses
import json
import pathlib

import torch
import torch_npu


class KVObserver:
    def reset_expert_cache_probe(self):
        runtimes={id(module.quant_method.runtime):module.quant_method.runtime
                  for module in self.model_runner.model.modules()
                  if getattr(getattr(module,'quant_method',None),'residency',None) is not None}
        for runtime in runtimes.values():
            torch.npu.current_stream().synchronize()
            if runtime.lookahead is not None:
                runtime.lookahead.close()
            runtime.fallback_valid=False
            for state in runtime.layers:
                state.slots.owners[:]=[None]*len(state.slots.owners)
                state.slots.recency[:]=[0]*len(state.slots.recency)
                state.slots.step=0
                state.recently_evicted=None
        return {'runtimes_cleared':len(runtimes)}

    def arm_mixed_batch_probe(self):
        """Observe one routed layer; direct calls use existing native metadata."""
        from vllm.forward_context import get_forward_context

        layers=[module for module in self.model_runner.model.modules()
                if getattr(getattr(module,'quant_method',None),'residency',None) is not None]
        assert len(layers)==40
        method=layers[0].quant_method
        original=method.apply
        observed=[]
        self._mixed_batch_probe=observed

        def watch(*args,**kwargs):
            metadata=get_forward_context().attn_metadata
            if isinstance(metadata,list):metadata=metadata[0] if metadata else None
            fields=[(getattr(v,'num_prefills',0),getattr(v,'num_decodes',0)) for v in metadata.values()] if isinstance(metadata,dict) else []
            prefills=max((p for p,_ in fields),default=0)
            decodes=max((d for _,d in fields),default=0)
            before=method.runtime.stats['fallback_forwards']
            result=original(*args,**kwargs)
            observed.append({'prefill':prefills,'decode':decodes,
                             'fallback_used':method.runtime.stats['fallback_forwards']==before+1,
                             'tokens':kwargs['topk_ids'].shape[0]})
            if len(observed)==256:method.apply=original
            return result

        method.apply=watch
        return True

    def read_mixed_batch_probe(self):
        return self._mixed_batch_probe

    def arm_logit_probe(self, name, forced_ids=None, steps=32, force_full=False,
                        save_logits=True, reference=None, layer_trace=False, sample_contract=None):
        if not name.replace('-', '').isalnum() or not 1 <= steps <= 32:
            raise ValueError('invalid fixed probe name or steps')
        if forced_ids is not None and len(forced_ids) != steps:
            raise ValueError('forced token count mismatch')
        path=pathlib.Path('/experiment/evidence')/('e3-logits-'+name)
        path.mkdir()
        runner=self.model_runner
        method=runner.model.compute_logits
        if getattr(self, '_active_logit_probe', False):
            raise RuntimeError('previous probe still active; restart isolated process')
        self._active_logit_probe=True
        ref_path=None if reference is None else pathlib.Path('/experiment/evidence')/('e3-logits-'+reference)
        if ref_path is not None:
            assert ref_path.is_dir() and ref_path.parent==path.parent
        comparisons=[]
        layer_comparisons=[]
        hooks=[]
        seen=[]
        def compare(a,b):
            dist=(a.float()-b.float()).abs()
            finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            valid=torch.isclose(a,b,rtol=.01,atol=.01)
            return {'allclose':bool(valid.all()),'finite':finite,'max_abs':float(dist.max()),
                    'mse':float(dist.square().mean()),'outside':int((~valid).sum())}
        if layer_trace:
            for layer_name,module in runner.model.named_modules():
                if hasattr(module,'quant_method') and hasattr(module,'w13_weight'):
                    original_forward=module.forward_impl
                    def trace(*args, layer_name=layer_name, original_forward=original_forward, **kwargs):
                        output=original_forward(*args,**kwargs)
                        value=output if isinstance(output,torch.Tensor) else output[0]
                        cpu=value.detach().cpu().contiguous()
                        filename='layer-'+layer_name+'-'+str(len(seen))+'.pt'
                        if ref_path is None:torch.save(cpu,path/filename)
                        else:layer_comparisons.append({'layer':layer_name,'step':len(seen),
                                                      **compare(cpu,torch.load(ref_path/filename,weights_only=True))})
                        return output
                    module.forward_impl=trace
                    hooks.append((module,original_forward))
        runtimes={id(module.quant_method.runtime):module.quant_method.runtime
                  for module in runner.model.modules() if getattr(getattr(module,'quant_method',None),'residency',None) is not None}
        if force_full:
            for runtime in runtimes.values():
                runtime._probe_original_select=runtime.select
                runtime.select=lambda residency, ids, prefill, runtime=runtime:runtime._probe_original_select(residency,ids,True)

        def compute(*args, **kwargs):
            logits=method(*args,**kwargs)
            if logits is None or logits.shape[0]!=1 or len(seen)>=steps:
                return logits
            index=len(seen)
            cpu=logits.detach().float().cpu().contiguous()
            selected=int(cpu.argmax())
            seen.append(selected)
            if save_logits:torch.save(cpu, path/(str(index)+'.pt'))
            if ref_path is not None:
                baseline=torch.load(ref_path/(str(index)+'.pt'),weights_only=True)
                comparisons.append({'step':index,'top1_equal':int(baseline.argmax())==selected,**compare(cpu,baseline)})
            if len(seen)==steps:
                (path/'observed.json').write_text(json.dumps({'argmax':seen,'forced_ids':forced_ids,'steps':steps,'force_full':force_full,
                                                            'comparisons':comparisons,'layers':layer_comparisons,'sample_contract':sample_contract}))
                runner.model.compute_logits=method
                self._active_logit_probe=False
                for module,original_forward in hooks:module.forward_impl=original_forward
                if force_full:
                    for runtime in runtimes.values():
                        runtime.select=runtime._probe_original_select
                        del runtime._probe_original_select
            if forced_ids is None:
                return logits
            fixed=torch.full_like(logits,-float('inf'))
            fixed[0,forced_ids[index]]=0.
            return fixed

        runner.model.compute_logits=compute
        return {'name':name,'steps':steps,'forced':forced_ids is not None,'force_full':force_full}

    def describe_routed_offload(self):
        runner = self.model_runner
        layers = []
        runtimes = {}
        for name, layer in runner.model.named_modules():
            method = getattr(layer, 'quant_method', None)
            residency = getattr(method, 'residency', None)
            if residency is None:
                continue
            runtime = method.runtime
            runtimes[id(runtime)] = runtime
            layers.append({'name': name, 'fields': {
                field: {'shape': list(getattr(layer, field).shape),
                        'dtype': str(getattr(layer, field).dtype),
                        'device': str(getattr(layer, field).device),
                        'format': int(torch_npu.get_npu_format(getattr(layer, field))),
                        'storage_bytes': getattr(layer, field).untyped_storage().nbytes()}
                for field in residency.store.layouts},
                'host_bytes': residency.store.host_bytes,
                'pinned_bytes': residency.store.pinned_bytes,
                'source_experts': residency.store.num_experts,
                'loaded_experts': residency.store.loaded,
                'slot_count': len(residency.slots.owners)})
        summaries=[]
        for runtime in runtimes.values():
            p=runtime.lookahead if hasattr(runtime,'lookahead') else None
            summaries.append({'host_bytes': runtime.host_bytes, 'pinned_bytes': runtime.pinned_bytes,
                              'stats': runtime.stats, 'fallback_valid': runtime.fallback_valid,
                              'fallback_bytes': sum(value.untyped_storage().nbytes()
                                                    for value in runtime.fallback.parameters()),
                              'layers': len(runtime.layers),
                              'prefetch': None if p is None else {'scheduled':p.prefetched,'useful':p.useful,'wasted':p.wasted,
                                                               'pending':p.pending is not None,'bytes':p.bytes}})
        return {'layers': layers, 'runtimes': summaries,
                'allocated': torch.npu.memory_allocated(), 'reserved': torch.npu.memory_reserved(),
                'peak_allocated': torch.npu.max_memory_allocated(),
                'peak_reserved': torch.npu.max_memory_reserved()}

    def describe_frozen_kv(self):
        runner = self.model_runner
        config = runner.kv_cache_config
        storages = {}
        views = []

        def visit(value, name):
            if isinstance(value, torch.Tensor):
                if value.device.type != 'npu':
                    return
                storage = value.untyped_storage()
                identity = storage.data_ptr()
                if identity not in storages:
                    storages[identity] = {'id': len(storages), 'bytes': storage.nbytes()}
                views.append({'name': name, 'shape': list(value.shape),
                              'stride': list(value.stride()), 'dtype': str(value.dtype),
                              'storage_id': storages[identity]['id'],
                              'storage_offset': value.storage_offset()})
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    visit(item, name + '/' + str(index))
            elif isinstance(value, dict):
                for key, item in value.items():
                    visit(item, name + '/' + str(key))

        visit(runner.kv_caches, 'raw')
        for name, layer in runner.compilation_config.static_forward_context.items():
            visit(getattr(layer, 'kv_cache', None), name)
        allocations = [dataclasses.asdict(tensor) for tensor in config.kv_cache_tensors]
        groups = [{'layers': list(group.layer_names),
                   'spec_type': type(group.kv_cache_spec).__name__,
                   'spec': dataclasses.asdict(group.kv_cache_spec)}
                  for group in config.kv_cache_groups]
        result = {'runner': type(runner).__module__ + '.' + type(runner).__name__,
                'budget_bytes': runner.cache_config.kv_cache_memory_bytes,
                'num_blocks': config.num_blocks,
                'planned_tensors': allocations,
                'planned_bytes': sum(tensor['size'] for tensor in allocations),
                'storages': list(storages.values()),
                'actual_unique_storage_bytes': sum(value['bytes'] for value in storages.values()),
                'views': views, 'groups': groups,
                'cache_dtype': runner.cache_config.cache_dtype,
                'mamba_cache_dtype': runner.cache_config.mamba_cache_dtype,
                'mamba_ssm_cache_dtype': runner.cache_config.mamba_ssm_cache_dtype}
        return json.loads(json.dumps(result, default=str))
