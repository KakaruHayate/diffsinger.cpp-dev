#!/usr/bin/env python3
"""Generate a vocoder parity case: mel/f0 input + torch reference waveform and stage dumps.

Case layout (little endian):
  int32 n_frames
  float32 mel[n_frames * 128]  (row-major [T,128], same as the vocoder ONNX input)
  float32 f0[n_frames]         (Hz, 0 = unvoiced)
  float32 ref_wav[n_samples]   (torch output of the reference generator)
Also writes ref_stage_<name>.bin for layer-by-layer debugging.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

WEIGHTS = weights_root()
VOC_DIR = os.path.join(WEIGHTS, 'checkpoints', 'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02')
LRELU = 0.1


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
    mel_t = torch.from_numpy(mel.T[None])       # [1,128,T]
    f0_t = torch.from_numpy(f0[None])           # [1,T]

    stages = {}
    with torch.no_grad():
        har = gen.fastsinegen(f0_t)             # [1,1,T*64]
        stages['source'] = har
        x = gen.conv_pre(mel_t)                 # [1,512,T]
        stages['conv_pre'] = x
        n_ups, n_kern = gen.num_upsamples, gen.num_kernels
        for i in range(n_ups):
            x = F.leaky_relu(x, LRELU)
            x = gen.ups[i](x)
            stages[f'up{i}'] = x
            if i == 1:
                x = x + gen.source_conv(har)
                stages['up1_src'] = x
            xs = None
            for j in range(n_kern):
                rb = gen.resblocks[i * n_kern + j](x)
                xs = rb if xs is None else xs + rb
            x = xs / n_kern
            stages[f'res{i}'] = x
        x = F.leaky_relu(x)
        x = gen.conv_post(x)
        stages['conv_post'] = x
        wav = torch.tanh(x).squeeze(1)[0]

    with open(os.path.join(args.out, 'in.bin'), 'wb') as f:
        np.int32(T).tofile(f)
        mel.tofile(f)
        f0.tofile(f)
    np.ascontiguousarray(wav.numpy()).tofile(os.path.join(args.out, 'ref_wav.bin'))
    for name, t in stages.items():
        a = t.detach().cpu().numpy().astype(np.float32)
        np.ascontiguousarray(a).tofile(os.path.join(args.out, f'ref_stage_{name}.bin'))
    print(f'[vocoder case] {args.out}: T={T} samples={wav.numel()} peak={abs(wav).max():.4f}')
    for name, t in stages.items():
        print('  stage', name, tuple(t.shape))


if __name__ == '__main__':
    main()
