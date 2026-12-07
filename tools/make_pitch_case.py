#!/usr/bin/env python3
"""Generate a pitch-stage case + ONNX references (deterministic: RandomNormalLike -> noise constant).

Inputs (saved to in.bin):
  int32 Tph, int32 T, int32 N
  int32 tokens[Tph], int32 languages[Tph], int32 ph_dur[Tph]
  float note_midi[N], int32 note_rest[N], int32 note_dur[N]
  float pitch[T], float expr[T], int32 retake[T]
  float spk[T*384], float noise[T*64]
References: ref_pitch_cond.bin [T,384], ref_base_pitch.bin [T], ref_pitch_pred.bin [T]
"""
import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

ART = artifacts_dir("1115_variance")


def spread(total, n, rng, lo=1, hi=8):
    d = rng.integers(lo, hi + 1, n)
    d = np.maximum(1, np.round(d / d.sum() * total).astype(np.int64))
    d[-1] += total - d.sum()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-tokens', type=int, default=30)
    ap.add_argument('--n-notes', type=int, default=16)
    ap.add_argument('--n-frames', type=int, default=140)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--retake-all', action='store_true')
    ap.add_argument('--retake-none', action='store_true')
    ap.add_argument('--steps', type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    Tph, N, T = args.n_tokens, args.n_notes, args.n_frames
    R = 64

    tokens = rng.integers(1, 180, Tph).astype(np.int64)
    languages = np.zeros(Tph, dtype=np.int64)
    ph_dur = spread(T, Tph, rng)
    note_dur = spread(T, N, rng)
    note_midi = rng.uniform(50, 80, N).astype(np.float32)
    note_rest = (rng.random(N) < 0.1).astype(np.int64)
    pitch = note_midi[np.minimum(np.repeat(np.arange(N), note_dur), N - 1)] + rng.uniform(-2, 2, T).astype(np.float32)
    pitch = pitch.astype(np.float32)
    expr = rng.uniform(0.0, 1.0, T).astype(np.float32)
    retake = np.zeros(T, dtype=np.int64)
    retake[: T // 3] = 1
    retake[2 * T // 3:] = (rng.random(T - 2 * T // 3) < 0.5).astype(np.int64)
    if args.retake_all:
        retake[:] = 1
    if args.retake_none:
        retake[:] = 0
    spk = np.zeros((T, 384), dtype=np.float32)
    noise = rng.standard_normal((T, R)).astype(np.float32)

    # linguistic encoder (phoneme mode)
    ling = ort.InferenceSession(os.path.join(ART, '1115_variance.linguistic.onnx'),
                                providers=['CPUExecutionProvider'])
    encoder_out = ling.run(None, {'tokens': tokens[None], 'ph_dur': ph_dur[None],
                                  'languages': languages[None]})[0]

    # pitch graph with deterministic noise
    m = onnx.load(os.path.join(ART, '1115_variance.pitch.onnx'))
    for name, dims in (('pitch_cond', [1, 'n_frames', 384]),
                       ('/Add_output_0', [1, 'n_frames', 384]),
                       ('/Add_1_output_0', [1, 'n_frames', 384]),
                       ('/delta_pitch_embed/Add_output_0', [1, 'n_frames', 384]),
                       ('/melody_encoder/out_proj/Add_output_0', [1, 'n_notes', 384]),
                       ('base_pitch', [1, 'n_frames'])):
        if name in [o.name for o in m.graph.output]:
            continue
        m.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, dims))
    rand = None
    for n in m.graph.node:
        if n.op_type == 'RandomNormalLike':
            rand = n
            break
    assert rand is not None
    out_name = rand.output[0]
    value = numpy_helper.from_array(noise.T[None, None, :, :].astype(np.float32), name='noise_value')
    rand.op_type = 'Constant'
    del rand.input[:]
    del rand.attribute[:]
    rand.attribute.extend([onnx.AttributeProto(name='value', type=onnx.AttributeProto.TENSOR,
                                               t=value)])
    sess = ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])
    outs = sess.run(None, {
        'encoder_out': encoder_out, 'ph_dur': ph_dur[None],
        'note_midi': note_midi[None], 'note_rest': note_rest.astype(bool)[None],
        'note_dur': note_dur[None], 'pitch': pitch[None], 'expr': expr[None],
        'retake': retake.astype(bool)[None], 'spk_embed': spk[None],
        'steps': np.array(args.steps, dtype=np.int64),
    })
    names = [o.name for o in sess.get_outputs()]
    data = dict(zip(names, outs))
    pitch_pred = data['pitch_pred'][0]
    pitch_cond = data['pitch_cond'][0]
    base_pitch = data['base_pitch'][0]
    print('pitch_pred range', pitch_pred.min(), pitch_pred.max(),
          'cond', pitch_cond.shape, 'base', base_pitch.shape)

    with open(os.path.join(args.out, 'in.bin'), 'wb') as f:
        np.int32(Tph).tofile(f)
        np.int32(T).tofile(f)
        np.int32(N).tofile(f)
        tokens.astype(np.int32).tofile(f)
        languages.astype(np.int32).tofile(f)
        ph_dur.astype(np.int32).tofile(f)
        note_midi.astype(np.float32).tofile(f)
        note_rest.astype(np.int32).tofile(f)
        note_dur.astype(np.int32).tofile(f)
        pitch.astype(np.float32).tofile(f)
        expr.astype(np.float32).tofile(f)
        retake.astype(np.int32).tofile(f)
        spk.astype(np.float32).tofile(f)
        noise.astype(np.float32).tofile(f)
    for nm, safe in (('/Add_output_0', 'add_cond_mel'), ('/Add_1_output_0', 'add1_retake'),
                     ('/delta_pitch_embed/Add_output_0', 'delta_embed'),
                     ('/melody_encoder/out_proj/Add_output_0', 'melody')):
        if nm in data:
            np.ascontiguousarray(np.array(data[nm])[0]).tofile(os.path.join(args.out, 'ref_' + safe + '.bin'))
    np.ascontiguousarray(pitch_cond).tofile(os.path.join(args.out, 'ref_pitch_cond.bin'))
    np.ascontiguousarray(base_pitch).tofile(os.path.join(args.out, 'ref_base_pitch.bin'))
    np.ascontiguousarray(pitch_pred).tofile(os.path.join(args.out, 'ref_pitch_pred.bin'))
    print('[pitch case]', args.out, 'Tph', Tph, 'T', T, 'N', N)


if __name__ == '__main__':
    main()






