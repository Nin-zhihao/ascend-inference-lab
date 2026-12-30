"""Audit the integer matvec against int64, using checkpoint bytes and corner cases."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
import time

import numpy as np


def load_expert(root, layer, expert):
    index = json.loads((root / 'quant_model_weights.safetensors.index.json').read_text())['weight_map']
    prefix = f'model.language_model.layers.{layer}.mlp.experts.{expert}.'
    tensors = {}
    for projection in ('gate_proj', 'up_proj', 'down_proj'):
        result = []
        for field, dtype in [('weight', np.int8), ('weight_scale', '<f4'), ('weight_offset', '<f4')]:
            name = f'{prefix}{projection}.{field}'
            with (root / index[name]).open('rb') as handle:
                length, = struct.unpack('<Q', handle.read(8))
                metadata = json.loads(handle.read(length))[name]
                start, end = metadata['data_offsets']
                handle.seek(8 + length + start)
                data = np.frombuffer(handle.read(end - start), dtype=dtype).reshape(metadata['shape'])
                result.append(data)
        if np.any(result[2] != 0):
            raise ValueError(f'Unsupported nonzero ModelSlim offset at {prefix}{projection}')
        tensors[projection] = (result[0], result[1].ravel())
    return tensors


class Matvec:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path.resolve()))
        self.lib.w8_isa_mask.argtypes = []
        self.lib.w8_isa_mask.restype = ct.c_int
        self.mask = self.lib.w8_isa_mask()
        self.call = self.lib.w8_matvec
        self.call.argtypes = [ct.c_void_p] * 4 + [ct.c_size_t, ct.c_size_t, ct.c_int]
        self.call.restype = ct.c_int

    def run(self, x, w, sums, out, mode):
        code = self.call(x.ctypes.data, w.ctypes.data, sums.ctypes.data, out.ctypes.data,
                         w.shape[1], w.shape[0], mode)
        if code:
            raise RuntimeError(f'Unsupported dimensions or ISA: {w.shape}, mode={mode}, mask={self.mask}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    dot = Matvec(args.library)
    if dot.mask != 7:
        raise RuntimeError(f'All three paths required for this experiment, mask={dot.mask}')
    rng = np.random.default_rng(910)
    rows_tested = 0
    timings = {}

    def check(w, x, timing=None):
        nonlocal rows_tested
        sums = w.sum(axis=1, dtype=np.int32)
        want = (w.astype(np.int64) @ x.astype(np.int64)).astype(np.int32)
        out = np.empty(w.shape[0], dtype=np.int32)
        for mode, label in enumerate(('scalar', 'avx2', 'avx-vnni')):
            dot.run(x, w, sums, out, mode)
            np.testing.assert_array_equal(want, out, err_msg=f'{label}, width={len(x)}')
        rows_tested += len(out)
        if timing is None:
            return
        groups = {mode: [] for mode in range(3)}
        for _ in range(10):
            for mode in groups:
                dot.run(x, w, sums, out, mode)
        for _ in range(100):
            for mode in rng.permutation(3):
                begin = time.perf_counter_ns()
                dot.run(x, w, sums, out, int(mode))
                groups[mode].append((time.perf_counter_ns() - begin) / 1000)
        timings[timing] = {label: dict(p50_us=float(np.median(groups[mode])),
                                      p95_us=float(np.percentile(groups[mode], 95)))
                           for mode, label in enumerate(('scalar', 'avx2', 'avx-vnni'))}

    for width in (1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 512, 2048, 32768):
        rng_w = rng.integers(-128, 128, (9, width), dtype=np.int8)
        rng_w[0] = -128
        rng_w[1] = 127
        rng_w[2, ::2] = -128
        rng_w[2, 1::2] = 127
        for x in (np.full(width, -128, np.int8), np.full(width, 127, np.int8),
                  rng.integers(-128, 128, width, dtype=np.int8)):
            check(rng_w, x)
    for layer, expert in ((0, 0), (20, 113), (39, 255)):
        for name, (weights, _) in load_expert(args.checkpoint, layer, expert).items():
            x = rng.integers(-128, 128, weights.shape[1], dtype=np.int8)
            check(weights, x, timing=f'{layer}/{expert}/{name}')
    print(json.dumps(dict(isa_mask=dot.mask, affinity=sorted(__import__('os').sched_getaffinity(0)),
                          exact_rows_per_mode=rows_tested, seed=910, timings=timings), indent=2))


if __name__ == '__main__':
    main()
