#!/usr/bin/env python3
"""Generate an acoustic-stage case and ONNX references for deterministic intermediates.

Exports 'condition' (fs2 output) and 'aux_mel' (aux decoder output) from the acoustic ONNX
by appending them as graph outputs, then runs ORT with a fixed input set.
"""
import argparse
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

ART = artifacts_dir("1115_acoustic")
ONNX = os.path.join(ART, '1115_acoustic.onnx')


def spread(total, n, rng):
    """random positive durations summing to `total`, length n"""
    d = rng.integers(1, 9, n)
    d = np.maximum(1, np.round(d / d.sum() * total).astype(np.int64))
    d[-1] += total - d.sum()
    if d[-1] < 1:
        d[-1] = 1
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-tokens', type=int, default=30)
    ap.add_argument('--n-frames', type=int, default=120)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    T_ph = args.n_tokens
    T = args.n_frames

    tokens = rng.integers(1, 180, T_ph).astype(np.int64)
    languages = np.zeros(T_ph, dtype=np.int64)
    durations = spread(T, T_ph, rng)
    assert durations.sum() == T
    f0 = rng.uniform(100, 400, T).astype(np.float32)
    breathiness = rng.uniform(-60, -20, T).astype(np.float32)
    voicing = rng.uniform(-60, -5, T).astype(np.float32)
    tension = rng.uniform(-3, 3, T).astype(np.float32)
    gender = rng.uniform(-1, 1, T).astype(np.float32)
    velocity = rng.uniform(0.5, 2.0, T).astype(np.float32)
    spk = np.zeros((1, T, 384), dtype=np.float32)
    depth = np.array(0.6, dtype=np.float32)
    steps = np.array(20, dtype=np.int64)

    fe = {
        'tokens': tokens[None], 'languages': languages[None], 'durations': durations[None],
        'f0': f0[None], 'breathiness': breathiness[None], 'voicing': voicing[None],
        'tension': tension[None], 'gender': gender[None], 'velocity': velocity[None],
        'spk_embed': spk, 'depth': depth, 'steps': steps,
    }

    m = onnx.load(ONNX, load_external_data=False)
    existing = {o.name for o in m.graph.output}
    for name, dim in (('condition', 384), ('aux_mel', 128),
                         ('/fs2/encoder/Mul_6_output_0', 384),
                         ('/fs2/GatherElements_output_0', 384),
                         ('/fs2/Reshape_3_output_0', 384),
                         ('/fs2/stretch_embed_rnn/Transpose_1_output_0', 384),
                         ('/fs2/pitch_embed/Add_output_0', 384),
                         ('/fs2/ReduceSum_1_output_0', 384),
                         ('/fs2/key_shift_embed/Add_output_0', 384),
                         ('/fs2/speed_embed/Add_output_0', 384),
                         ('/fs2/Add_2_output_0', 384),
                         ('/fs2/Add_3_output_0', 384),
                         ('/fs2/Add_5_output_0', 384),
                         ('/fs2/Add_6_output_0', 384)):
        if name in existing:
            continue
        vi = helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 'n_frames', dim])
        m.graph.output.append(vi)
    m.graph.output.append(helper.make_tensor_value_info('/fs2/Cast_6_output_0', TensorProto.INT64, [1, 'n_frames']))
    sess = ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])
    names = [o.name for o in sess.get_outputs()]
    outs = sess.run(None, fe)
    data = dict(zip(names, outs))
    cond = data['condition'][0]
    aux = data['aux_mel'][0]
    print('condition', cond.shape, 'aux_mel', aux.shape)

    with open(os.path.join(args.out, 'in.bin'), 'wb') as f:
        np.int32(T_ph).tofile(f)
        np.int32(T).tofile(f)
        tokens.astype(np.int32).tofile(f)
        languages.astype(np.int32).tofile(f)
        durations.astype(np.int32).tofile(f)
        f0.astype(np.float32).tofile(f)
        breathiness.astype(np.float32).tofile(f)
        voicing.astype(np.float32).tofile(f)
        tension.astype(np.float32).tofile(f)
        gender.astype(np.float32).tofile(f)
        velocity.astype(np.float32).tofile(f)
        spk.astype(np.float32).tofile(f)
    np.ascontiguousarray(np.array(data['/fs2/Cast_6_output_0']).astype(np.int64).ravel()).tofile(os.path.join(args.out, 'ref_stretch_idx.bin'))
    for nm in list(data.keys()):
        if nm in ('condition', 'aux_mel') or (nm.startswith('/fs2/') and nm != '/fs2/Cast_6_output_0'):
            arr = np.array(data[nm])
            arr = arr[0] if arr.ndim == 3 else arr
            safe = nm.replace('/', '_').replace('_output_0', '').strip('_')
            np.ascontiguousarray(arr).tofile(os.path.join(args.out, 'ref_' + safe + '.bin'))
    np.ascontiguousarray(cond).tofile(os.path.join(args.out, 'ref_condition.bin'))
    np.ascontiguousarray(aux).tofile(os.path.join(args.out, 'ref_aux.bin'))
    print('[acoustic case]', args.out, 'T_ph', T_ph, 'T', T)


if __name__ == '__main__':
    main()










