#!/usr/bin/env python3
"""Generate variance-stage case + ONNX refs (deterministic noise; retake modes)."""
import argparse, os
import numpy as np
import onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

ART = artifacts_dir("1115_variance")
FEATS = ['breathiness', 'voicing', 'tension']
RANGES = {'breathiness': (-60, -20), 'voicing': (-60, -2), 'tension': (-5, 5)}


def spread(total, n, rng):
    d = rng.integers(1, 9, n)
    d = np.maximum(1, np.round(d / d.sum() * total).astype(np.int64))
    d[-1] += total - d.sum()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-tokens', type=int, default=30)
    ap.add_argument('--n-frames', type=int, default=140)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--retake', choices=['all', 'none', 'mixed'], default='mixed')
    ap.add_argument('--steps', type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    Tph, T, F, R = args.n_tokens, args.n_frames, 3, 24
    tokens = rng.integers(1, 180, Tph).astype(np.int64)
    languages = np.zeros(Tph, dtype=np.int64)
    ph_dur = spread(T, Tph, rng)
    pitch = rng.uniform(50, 80, T).astype(np.float32)
    values = np.stack([rng.uniform(*RANGES[f], T).astype(np.float32) for f in FEATS])  # [F,T]
    retake = np.zeros((F, T), dtype=np.int64)
    if args.retake == 'all':
        retake[:] = 1
    elif args.retake == 'mixed':
        retake[:, : T // 3] = 1
        retake[:, 2 * T // 3:] = (rng.random((F, T - 2 * T // 3)) < 0.5)
    spk = np.zeros((T, 384), dtype=np.float32)
    noise = rng.standard_normal((F, R, T)).astype(np.float32)

    ling = ort.InferenceSession(os.path.join(ART, '1115_variance.linguistic.onnx'),
                                providers=['CPUExecutionProvider'])
    enc = ling.run(None, {'tokens': tokens[None], 'ph_dur': ph_dur[None],
                          'languages': languages[None]})[0]

    m = onnx.load(os.path.join(ART, '1115_variance.variance.onnx'))
    if 'variance_cond' not in [o.name for o in m.graph.output]:
        m.graph.output.append(helper.make_tensor_value_info('variance_cond', TensorProto.FLOAT,
                                                            [1, 'n_frames', 384]))
    rand = [n for n in m.graph.node if n.op_type == 'RandomNormalLike'][0]
    value = numpy_helper.from_array(noise[None].astype(np.float32), name='noise_value')
    rand.op_type = 'Constant'
    del rand.input[:]
    del rand.attribute[:]
    rand.attribute.extend([onnx.AttributeProto(name='value', type=onnx.AttributeProto.TENSOR, t=value)])
    sess = ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])
    feed = {'encoder_out': enc, 'ph_dur': ph_dur[None], 'pitch': pitch[None],
            'retake': np.transpose(retake, (1, 0))[None].astype(bool),
            'spk_embed': spk[None], 'steps': np.array(args.steps, dtype=np.int64)}
    for f in FEATS:
        feed[f] = values[FEATS.index(f)][None]
    outs = sess.run(None, feed)
    data = dict(zip([o.name for o in sess.get_outputs()], outs))
    cond = data['variance_cond'][0]

    with open(os.path.join(args.out, 'in.bin'), 'wb') as fh:
        np.int32(Tph).tofile(fh); np.int32(T).tofile(fh)
        tokens.astype(np.int32).tofile(fh); languages.astype(np.int32).tofile(fh)
        ph_dur.astype(np.int32).tofile(fh)
        pitch.astype(np.float32).tofile(fh)
        for f in FEATS:
            values[FEATS.index(f)].astype(np.float32).tofile(fh)
        for f in FEATS:
            retake[FEATS.index(f)].astype(np.int32).tofile(fh)
        spk.astype(np.float32).tofile(fh)
        np.ascontiguousarray(noise.reshape(F * R, T).T).tofile(fh)
    np.ascontiguousarray(cond).tofile(os.path.join(args.out, 'ref_variance_cond.bin'))
    for f in FEATS:
        np.ascontiguousarray(data[f + '_pred'][0]).tofile(os.path.join(args.out, 'ref_' + f + '.bin'))
    print('[variance case]', args.out, 'Tph', Tph, 'T', T, 'retake', args.retake)


if __name__ == '__main__':
    main()
