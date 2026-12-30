"""Paired layer-0 replay. Input and merged output are on the host in all arms."""
import argparse
import ctypes
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu
from kt_kernel import KTMoEWrapper

import paged_w4_probe as native
from freeze_inputs import CASES, SPLITS, make_case
from slots import SynchronousExpertSlots

clock = time.perf_counter_ns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=('tune', 'screen'))
    parser.add_argument('threads', type=int)
    parser.add_argument('--paged-only', action='store_true')
    parser.add_argument('--profile-dir', type=Path)
    args = parser.parse_args()
    freeze = json.loads(Path('/probe/single-layer-freeze.json').read_text())['cases']
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    assert '910B' in torch.npu.get_device_name(0)
    torch.npu.config.allow_internal_format = True
    native.ACL = ctypes.CDLL('libascendcl.so').aclrtMemcpy
    native.ACL.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    method = native.NPUW4A8Int8MoEMethod(is_per_channel_weight=True)
    raw = native.load_rows()
    full = native.prepare(raw, method)
    slots = native.prepare({k: v[:112] for k, v in raw.items()}, method)
    host = native.physical_rows(full, 256)
    expert_bytes = sum(t.shape[1] for t in host.values())
    assert expert_bytes == 1609728

    def copy(expert, slot):
        for name, tensor in host.items():
            width = tensor.shape[1]
            ptr = getattr(slots, name).untyped_storage().data_ptr()
            native.physical_copy(ptr + slot * width, tensor[expert].data_ptr(), width, 1)

    if not args.paged_only:
        model_dir = Path('/tmp/kt-layer0')
        model_dir.mkdir()
        (model_dir / 'model.safetensors').symlink_to('/probe/layer0-bf16.safetensors')
        kt = KTMoEWrapper(layer_idx=0, num_experts=256, num_experts_per_tok=8,
                          hidden_size=2048, moe_intermediate_size=512, gpu_experts_mask=None,
                          cpuinfer_threads=args.threads, threadpool_count=1, weight_path=str(model_dir),
                          chunked_prefill_size=4096, method='BF16')
        kt.load_weights(torch.arange(256, dtype=torch.int64))
    stream = torch.npu.Stream()
    torch_npu.npu._subscribe_report(stream)
    try:
        for i, (case, rows) in enumerate(CASES):
            if case.startswith('verify') and case not in ('verify4', 'verify8', 'verify16'):
                continue
            fixture = make_case(case, rows, SPLITS[args.split], i)
            for field, array in fixture.items():
                assert hashlib.sha256(array.tobytes()).hexdigest() == freeze[f'{args.split}/{case}'][field]['sha256']
            x = torch.from_numpy(fixture['hidden_bf16'].view(np.int16)).view(torch.bfloat16)
            ids = fixture['ids'].reshape(-1)
            weights = torch.from_numpy(fixture['weights'])
            owner = fixture['slot_owner'].tolist()
            hot = np.isin(ids, owner)
            hot_map = {expert: idx for idx, expert in enumerate(owner)}
            cold_routes = torch.from_numpy(np.where(hot, -1, ids).reshape(rows, 8)).long()
            for rep in range(2 if args.profile_dir else 4):
                outputs = {}
                record = dict(case=case, split=args.split, rep=rep, warmup=rep == 0,
                              threads=args.threads, affinity=sorted(os.sched_getaffinity(0)), rows=rows,
                              cold_rows=int((~hot).sum()), unique_cold=len(set(ids[~hot].tolist())), arms={})
                for arm in ('BPK', 'PKB', 'KBP')[rep % 3]:
                    if arm == 'K' and args.paged_only:
                        continue
                    state = SynchronousExpertSlots(112, 256)
                    if arm != 'B':
                        state.stage(owner, copy)
                    profile = None
                    if args.profile_dir and rep == 1:
                        profile = torch_npu.profiler.profile(activities=[
                            torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU])
                        profile.start()
                    events = []
                    begin = clock()
                    flat = x.repeat_interleave(8, dim=0)
                    routed = torch.zeros_like(flat)
                    pages = 0
                    groups = 0
                    if arm == 'B':
                        routed = native.grouped(full, method, flat, ids, 256)
                        groups = 1
                    elif arm == 'P':
                        distinct = list(dict.fromkeys(ids.tolist()))
                        for j in range(0, len(distinct), 112):
                            wave = distinct[j:j+112]
                            start = clock()
                            mapping, n = state.stage(wave, copy)
                            staged = clock()
                            take = np.flatnonzero(np.isin(ids, wave))
                            routed[take] = native.grouped(slots, method, flat[take], [mapping[e] for e in ids[take]], 112)
                            events.append(dict(start=start, staged=staged, done=clock(), moves=n))
                            pages += n
                            groups += 1
                    else:
                        if not hot.all():
                            with torch.npu.stream(stream):
                                xn = x.npu()
                                kn = cold_routes.npu()
                                wn = weights.npu()
                                kt.copy_inputs_to_cpu_buffers(xn, kn, wn)
                                stamp = {}
                                def callback(call):
                                    stamp['cpu_start'] = clock()
                                    kt.run_pinned_forward_sync(*call)
                                    stamp['cpu_done'] = clock()
                                torch_npu.npu._launch_host_func(stream, callback, (xn, int(stream.npu_stream)))
                        selected = np.flatnonzero(hot)
                        if len(selected):
                            routed[selected] = native.grouped(slots, method, flat[selected], [hot_map[e] for e in ids[selected]], 112)
                            groups = 1
                        hot_done = clock()
                        if not hot.all():
                            stream.synchronize()
                            wait_done = clock()
                            with torch.npu.stream(stream):
                                cold_output = kt.copy_forward_output_to_device(xn).cpu().float()
                            assert 'cpu_done' in stamp
                            events.append(dict(**stamp, hot_done=hot_done, wait_done=wait_done))
                    out = (routed.view(rows,8,-1).float() * weights.unsqueeze(-1)).sum(1)
                    if arm == 'K' and not hot.all():
                        out += cold_output
                    outputs[arm] = out
                    record['arms'][arm] = dict(start=begin, wall_ns=clock()-begin, events=events,
                        weight_h2d_bytes=pages*expert_bytes, weight_copy_calls=pages*6, gmm_calls=groups*2,
                        kt_callbacks=int(arm=='K' and not hot.all()),
                        kt_d2h_input_payload_bytes=(4096+8*12)*rows if arm=='K' and not hot.all() else 0,
                        kt_h2d_output_payload_bytes=4096*rows if arm=='K' and not hot.all() else 0)
                    if profile is not None:
                        profile.stop()
                        trace = args.profile_dir / f'{case}-{arm}.json'
                        profile.export_chrome_trace(str(trace))
                        assert trace.stat().st_size > 0
                torch.testing.assert_close(outputs['B'],outputs['P'],rtol=.01,atol=.001)
                if args.paged_only:
                    print(json.dumps(record), flush=True)
                    continue
                assert torch.isfinite(outputs['K']).all()
                if hot.all():
                    torch.testing.assert_close(outputs['B'],outputs['K'],rtol=.01,atol=.001)
                record['k_relative_l2'] = ((outputs['K']-outputs['B']).norm()/outputs['B'].norm()).item()
                print(json.dumps(record), flush=True)
    finally:
        torch_npu.npu._unsubscribe_report(stream)


if __name__ == '__main__':
    main()
