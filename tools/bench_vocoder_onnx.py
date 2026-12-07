#!/usr/bin/env python3
"""Benchmark the exported PC-NSF-HiFiGAN ONNX vocoder on a rendered mel (DML / CPU EPs)."""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.path.join(ROOT, 'artifacts', 'vocoder', 'vocoder.onnx')


def read_render_case(path):
    raw = open(path, 'rb').read()
    off = 0

    def i32():
        nonlocal off
        v = np.frombuffer(raw[off:off + 4], dtype=np.int32)[0]; off += 4; return int(v)

    Tph, T, W = i32(), i32(), i32()
    off += 4 * Tph * 3
    off += 4 * W * 2
    f0 = np.frombuffer(raw[off:off + 4 * T], dtype=np.float32).copy()
    return f0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', default='testdata/e2e_1722')
    ap.add_argument('--mel', default='mel_vk.bin')
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--out', default='artifacts/vocoder/bench.json')
    args = ap.parse_args()
    case_dir = os.path.join(ROOT, args.case)
    mel_flat = np.fromfile(os.path.join(case_dir, args.mel), dtype=np.float32)
    n_frames = mel_flat.size // 128
    mel = mel_flat.reshape(n_frames, 128)[None]  # engine writes [T,128] row-major
    f0 = read_render_case(os.path.join(case_dir, 'render_case.bin'))[None]
    print(f'vocoder input: mel {mel.shape}, f0 {f0.shape}')
    results = {}
    for name, prov in [('dml', ['DmlExecutionProvider', 'CPUExecutionProvider']),
                       ('cpu', ['CPUExecutionProvider'])]:
        so = ort.SessionOptions()
        sess = ort.InferenceSession(ONNX, so, providers=prov)
        for _ in range(2):
            sess.run(None, {'mel': mel, 'f0': f0})
        best = 1e18
        wav = None
        for _ in range(args.iters):
            t0 = time.perf_counter()
            wav = sess.run(None, {'mel': mel, 'f0': f0})[0]
            best = min(best, (time.perf_counter() - t0) * 1e3)
        results[name] = best
        print(f'[vocoder {name}] {best:.1f} ms, samples={wav.shape[-1]}, '
              f'dur={wav.shape[-1] / 44100:.3f}s, peak={np.abs(wav).max():.4f}')
        np.ascontiguousarray(wav[0]).tofile(os.path.join(os.path.dirname(ONNX), f'wav_{name}.f32'))
    with open(os.path.join(ROOT, args.out), 'w') as f:
        json.dump(results, f, indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
