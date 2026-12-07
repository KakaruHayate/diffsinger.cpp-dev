#!/usr/bin/env python3
"""Profile the ONNX acoustic graph under DML EP to explain the shape-dependent cliff.

Runs the same graph at two frame counts with ORT profiling enabled and aggregates
per-execution-provider node time from the profile JSON.
"""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from ds_paths import artifacts_dir

ART_AC = os.path.join(artifacts_dir("1115_acoustic"), "1115_acoustic.onnx")


def run_case(T, frames, prof_prefix):
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = prof_prefix
    sess = ort.InferenceSession(ART_AC, so, providers=['DmlExecutionProvider', 'CPUExecutionProvider'])
    rng = np.random.default_rng(0)
    n_ph = T
    dur = np.ones(n_ph, np.int64)
    left = frames - n_ph
    for i in range(left):
        dur[i % n_ph] += 1
    feed = {
        'tokens': rng.integers(1, 180, (1, n_ph)).astype(np.int64),
        'languages': np.zeros((1, n_ph), np.int64),
        'durations': dur[None],
        'f0': rng.uniform(150, 350, (1, T)).astype(np.float32),
        'breathiness': rng.uniform(-60, -20, (1, T)).astype(np.float32),
        'voicing': rng.uniform(-60, -2, (1, T)).astype(np.float32),
        'tension': rng.uniform(-5, 5, (1, T)).astype(np.float32),
        'gender': np.zeros((1, T), np.float32),
        'velocity': np.ones((1, T), np.float32),
        'spk_embed': np.zeros((1, 1, 384), np.float32),
        'depth': np.array(0.6, np.float32),
        'steps': np.array(20, np.int64),
    }
    for _ in range(2):
        sess.run(None, feed)
    path = sess.end_profiling()
    events = json.load(open(path))
    by_provider = {}
    for e in events:
        if e.get('cat') != 'Node':
            continue
        args = e.get('args', {})
        prov = args.get('provider') or args.get('execution_provider') or 'unknown'
        by_provider.setdefault(prov, [0, 0.0])
        by_provider[prov][0] += 1
        by_provider[prov][1] += e.get('dur', 0) / 1000.0  # us -> ms
    print(f'--- frames={frames} (tokens={T}) profile={os.path.basename(path)} ---')
    for prov, (cnt, ms) in sorted(by_provider.items()):
        print(f'  {prov}: nodes={cnt}, total={ms:.1f} ms')
    return by_provider


if __name__ == '__main__':
    os.makedirs('tools/prof', exist_ok=True)
    run_case(386, 386, 'tools/prof/ac386')
    run_case(600, 600, 'tools/prof/ac600')
