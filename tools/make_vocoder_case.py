#!/usr/bin/env python3
"""Generate a vocoder parity case: mel/f0 input + torch reference waveform.

Case layout (little endian):
  int32 n_frames
  float32 mel[n_frames * 128]  (row-major [T,128], same as the vocoder ONNX input)
  float32 f0[n_frames]         (Hz, 0 = unvoiced)
  float32 ref_wav[n_samples]   (torch output of the reference generator)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

WEIGHTS = r'J:\MODEL1116\DiffSinger-merge-pr-333-mulaw'
VOC_DIR = os.path.join(WEIGHTS, 'checkpoints', 'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='testdata/vocoder0')
    ap.add_argument('--frames', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, WEIGHTS)
    from modules.nsf_hifigan.env import AttrDict
    from modules.nsf_hifigan.models import Generator

    cfg = json.load(open(os.path.join(VOC_DIR, 'config.json')))
    gen = Generator(AttrDict(cfg)).eval()
    ckpt = torch.load(os.path.join(VOC_DIR, 'model.ckpt'), map_location='cpu', weights_only=False)
    gen.load_state_dict(ckpt['generator'], strict=True)
    gen.remove_weight_norm()

    rng = np.random.default_rng(args.seed)
    T = args.frames
    mel = rng.standard_normal((T, 128)).astype(np.float32) * 0.5 - 3.0
    f0 = rng.uniform(120, 400, T).astype(np.float32)
    f0[rng.random(T) < 0.2] = 0.0  # unvoiced frames
    with torch.no_grad():
        wav = gen(torch.from_numpy(mel.T[None]), torch.from_numpy(f0[None])).squeeze(1).numpy()[0]
    with open(os.path.join(args.out, 'in.bin'), 'wb') as f:
        np.int32(T).tofile(f)
        mel.tofile(f)
        f0.tofile(f)
    np.ascontiguousarray(wav).tofile(os.path.join(args.out, 'ref_wav.bin'))
    print(f'[vocoder case] {args.out}: T={T} samples={wav.size} peak={np.abs(wav).max():.4f}')


if __name__ == '__main__':
    main()
