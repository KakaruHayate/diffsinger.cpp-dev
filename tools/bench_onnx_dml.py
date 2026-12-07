#!/usr/bin/env python3
"""Benchmark the ONNX reference pipeline (DML and CPU EPs) on the same render cases.

Pipeline: duration (linguistic + dur) -> variance (linguistic + variance) -> acoustic.
Inputs come from tools/make_render_case.py cases (testdata/e2e_*). Durations are integerised
with the same cumsum/round-half-even rule as the engine, so both pipelines run on identical
frame counts and curves.
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART_DUR = r'J:\MODEL1116\DiffSinger-merge-pr-333-mulaw\artifacts\1115_duration'
ART_VAR = r'J:\MODEL1116\DiffSinger-merge-pr-333-mulaw\artifacts\1115_variance'
ART_AC = r'J:\MODEL1116\DiffSinger-merge-pr-333-mulaw\artifacts\1115_acoustic'


def read_render_case(path):
    raw = open(path, 'rb').read()
    off = 0

    def i32():
        nonlocal off
        v = np.frombuffer(raw[off:off + 4], dtype=np.int32)[0]
        off += 4
        return int(v)

    def f32(n):
        nonlocal off
        v = np.frombuffer(raw[off:off + 4 * n], dtype=np.float32).copy()
        off += 4 * n
        return v

    Tph, T, W = i32(), i32(), i32()
    tokens = np.frombuffer(raw[off:off + 4 * Tph], dtype=np.int32).copy(); off += 4 * Tph
    langs = np.frombuffer(raw[off:off + 4 * Tph], dtype=np.int32).copy(); off += 4 * Tph
    midi = np.frombuffer(raw[off:off + 4 * Tph], dtype=np.int32).copy(); off += 4 * Tph
    wdiv = np.frombuffer(raw[off:off + 4 * W], dtype=np.int32).copy(); off += 4 * W
    wdur = np.frombuffer(raw[off:off + 4 * W], dtype=np.int32).copy(); off += 4 * W
    f0 = f32(T); gender = f32(T); velocity = f32(T); spk = f32(384)
    return dict(tokens=tokens, languages=langs, ph_midi=midi, word_div=wdiv, word_dur=wdur,
                f0=f0, gender=gender, velocity=velocity, spk=spk, n_frames=T)


def integerise(ph_dur):
    acc, prev = 0.0, 0
    out = np.zeros(len(ph_dur), dtype=np.int64)
    for i, d in enumerate(ph_dur):
        acc += float(d)
        r = int(np.rint(acc))
        out[i] = r - prev
        prev = r
    return out


def resample(x, n_out):
    if len(x) == n_out:
        return x
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


class OnnxPipeline:
    def __init__(self, providers):
        mk = lambda p: ort.InferenceSession(p, providers=providers)
        self.d_ling = mk(os.path.join(ART_DUR, '1115_duration.linguistic.onnx'))
        self.dur = mk(os.path.join(ART_DUR, '1115_duration.dur.onnx'))
        self.v_ling = mk(os.path.join(ART_VAR, '1115_variance.linguistic.onnx'))
        self.var = mk(os.path.join(ART_VAR, '1115_variance.variance.onnx'))
        self.ac = mk(os.path.join(ART_AC, '1115_acoustic.onnx'))
        self.steps = 20

    def run(self, c):
        t0 = time.perf_counter()
        enc, xm = self.d_ling.run(None, {'tokens': c['tokens'][None].astype(np.int64),
                                         'languages': c['languages'][None].astype(np.int64),
                                         'word_div': c['word_div'][None].astype(np.int64),
                                         'word_dur': c['word_dur'][None].astype(np.int64)})
        ph_dur = self.dur.run(None, {'encoder_out': enc, 'x_masks': xm,
                                     'ph_midi': c['ph_midi'][None].astype(np.int64),
                                     'word_div': c['word_div'][None].astype(np.int64),
                                     'word_dur': c['word_dur'][None].astype(np.int64),
                                     'spk_embed': c['spk'][None, None, :]})[0][0].astype(np.float32)
        frames = integerise(ph_dur)
        T = int(frames.sum())
        f0 = resample(c['f0'], T)
        gender = resample(c['gender'], T)
        velocity = resample(c['velocity'], T)
        t1 = time.perf_counter()
        pitch = 69.0 + 12.0 * np.log2(np.maximum(1e-3, f0) / 440.0)
        venc = self.v_ling.run(None, {'tokens': c['tokens'][None].astype(np.int64),
                                      'ph_dur': frames[None].astype(np.int64),
                                      'languages': c['languages'][None].astype(np.int64)})[0]
        preds = self.var.run(None, {
            'encoder_out': venc, 'ph_dur': frames[None], 'pitch': pitch[None].astype(np.float32),
            'breathiness': np.zeros((1, T), np.float32), 'voicing': np.zeros((1, T), np.float32),
            'tension': np.zeros((1, T), np.float32),
            'retake': np.ones((1, T, 3), bool), 'spk_embed': c['spk'][None, None, :],
            'steps': np.array(self.steps, np.int64)})
        t2 = time.perf_counter()
        mel = self.ac.run(None, {
            'tokens': c['tokens'][None].astype(np.int64),
            'languages': c['languages'][None].astype(np.int64),
            'durations': frames[None].astype(np.int64), 'f0': f0[None],
            'breathiness': preds[0].reshape(1, -1), 'voicing': preds[1].reshape(1, -1),
            'tension': preds[2].reshape(1, -1),
            'gender': gender[None], 'velocity': velocity[None], 'spk_embed': c['spk'][None, None, :],
            'depth': np.array(0.6, np.float32), 'steps': np.array(self.steps, np.int64)})[0]
        t3 = time.perf_counter()
        return dict(frames=T, duration=(t1 - t0) * 1e3, variance=(t2 - t1) * 1e3,
                    acoustic=(t3 - t2) * 1e3, e2e=(t3 - t0) * 1e3)


def bench_case(pipe, case, iters, warmup=2):
    for _ in range(warmup):
        pipe.run(case)
    best = {}
    last = None
    for _ in range(iters):
        last = pipe.run(case)
        for k, v in last.items():
            if k == 'frames':
                continue
            best[k] = min(best.get(k, 1e18), v)
    best['frames'] = last['frames']
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', nargs='+',
                    default=['testdata/e2e_386', 'testdata/e2e_600', 'testdata/e2e_1722'])
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--out', default='tools/bench_onnx_dml.json')
    args = ap.parse_args()
    results = {}
    for prov_name, prov in [('dml', ['DmlExecutionProvider', 'CPUExecutionProvider']),
                            ('cpu', ['CPUExecutionProvider'])]:
        pipe = OnnxPipeline(prov)
        for case_dir in args.cases:
            name = os.path.basename(case_dir.rstrip('/\\'))
            case = read_render_case(os.path.join(ROOT, case_dir, 'render_case.bin'))
            r = bench_case(pipe, case, args.iters)
            results.setdefault(name, {})[prov_name] = r
            print(f'[onnx {prov_name}] {name}: e2e {r["e2e"]:.1f} ms '
                  f'(dur {r["duration"]:.1f}, var {r["variance"]:.1f}, ac {r["acoustic"]:.1f}; '
                  f'frames {r["frames"]})')
    with open(os.path.join(ROOT, args.out), 'w') as f:
        json.dump(results, f, indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
