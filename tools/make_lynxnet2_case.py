#!/usr/bin/env python3
"""Generate input/reference tensors for the LYNXNet2 backbone parity test.

Reference is a pure-torch reimplementation of modules/backbones/lynxnet2.py built from the
checkpoint state dict, so the C++ graph is validated independently of ONNX.

Usage:
  python tools/make_lynxnet2_case.py --kind variance --prefix pitch_predictor.velocity_fn \
      --in-dims 64 --n-feats 1 --channels 512 --layers 6 --kernel 31 --hidden 384 \
      --glu softsign --out testdata/lynx2_pitch --t-frames 40
  python tools/make_lynxnet2_case.py --kind acoustic --prefix diffusion.velocity_fn \
      --in-dims 128 --n-feats 1 --channels 1024 ...
"""
import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT


def load_sd(kind):
    root = checkpoints_dir()
    name = {'variance': '1115_variance/model_ckpt_steps_44000.ckpt',
            'acoustic': '1115_acoustic/model_ckpt_steps_80000.ckpt'}[kind]
    ck = torch.load(os.path.join(root, name), map_location='cpu', weights_only=False)
    return {k[len('model.'):]: v.float() for k, v in ck['state_dict'].items()}


class RefLynxNet2(torch.nn.Module):
    def __init__(self, sd, prefix, in_dims, n_feats, channels, layers, kernel, hidden, glu):
        super().__init__()
        self.sd = sd
        self.p = prefix
        self.in_dims, self.n_feats = in_dims, n_feats
        self.C, self.F, self.L, self.K, self.H = channels, n_feats, layers, kernel, hidden
        self.inner = channels
        self.softsign = glu == 'softsign'

    def lin(self, name, x):
        w = self.sd[self.p + '.' + name + '.weight']
        b = self.sd.get(self.p + '.' + name + '.bias')
        return F.linear(x, w, b)

    def ln(self, name, x):
        w = self.sd[self.p + '.' + name + '.weight']
        b = self.sd[self.p + '.' + name + '.bias']
        return F.layer_norm(x, (self.C,), w, b, 1e-5)

    def forward(self, spec, cond, step):
        B = 1
        x = spec[:, 0] if self.n_feats == 1 else spec.flatten(1, 2)   # [B, IN, T]
        x = self.lin('input_projection', x.transpose(1, 2))           # [B,T,C]
        cp_w = self.sd[self.p + '.conditioner_projection.weight']
        cp_b = self.sd[self.p + '.conditioner_projection.bias']
        cp = F.conv1d(cond, cp_w, cp_b)                               # [B,C,T]
        x = x + cp.transpose(1, 2)
        # sinusoidal step embedding + MLP
        C = self.C
        half = C // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, dtype=torch.float32) * -emb)
        e = step * emb
        e = torch.cat((e.sin(), e.cos()), dim=-1)[None]               # [1,C]
        s = F.linear(e, self.sd[self.p + '.diffusion_embedding.1.weight'],
                     self.sd[self.p + '.diffusion_embedding.1.bias'])
        s = F.gelu(s)
        s = F.linear(s, self.sd[self.p + '.diffusion_embedding.3.weight'],
                     self.sd[self.p + '.diffusion_embedding.3.bias'])
        x = x + s[:, None, :]
        for l in range(self.L):
            p = f'{self.p}.residual_layers.{l}.net'
            y = self.ln(f'residual_layers.{l}.net.0', x)
            y = y.transpose(1, 2)                                     # [B,C,T]
            w = self.sd[p + '.2.weight']
            b = self.sd[p + '.2.bias']
            y = F.conv1d(y, w, b, padding=self.K // 2, groups=self.C)
            y = y.transpose(1, 2)
            y = self.lin(f'residual_layers.{l}.net.4', y)
            out, gate = torch.split(y, y.shape[-1] // 2, dim=-1)
            y = out * (F.softsign(gate) if self.softsign else F.silu(gate))
            y = self.lin(f'residual_layers.{l}.net.6', y)
            out, gate = torch.split(y, y.shape[-1] // 2, dim=-1)
            y = out * (F.softsign(gate) if self.softsign else F.silu(gate))
            y = self.lin(f'residual_layers.{l}.net.8', y)
            x = x + y
        x = self.ln('norm', x)
        x = self.lin('output_projection', x)
        x = x.transpose(1, 2)
        if self.n_feats == 1:
            return x[:, :, None, :]
        return x.reshape(-1, self.n_feats, self.in_dims, x.shape[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=['variance', 'acoustic'])
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--in-dims', type=int, required=True)
    ap.add_argument('--n-feats', type=int, default=1)
    ap.add_argument('--channels', type=int, required=True)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--kernel', type=int, default=31)
    ap.add_argument('--hidden', type=int, default=384)
    ap.add_argument('--glu', default='softsign')
    ap.add_argument('--t-frames', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sd = load_sd(args.kind)
    m = RefLynxNet2(sd, args.prefix, args.in_dims, args.n_feats, args.channels,
                    args.layers, args.kernel, args.hidden, args.glu).eval()
    T = args.t_frames
    IN = args.in_dims * args.n_feats
    spec = torch.from_numpy(rng.standard_normal((1, args.n_feats, args.in_dims, T)).astype(np.float32))
    cond = torch.from_numpy(rng.standard_normal((1, args.hidden, T)).astype(np.float32))
    step = torch.tensor([float(rng.uniform(0, 1000))], dtype=torch.float32)
    with torch.no_grad():
        out = m(spec, cond, step)
    out = out[0, :, 0, :].numpy() if args.n_feats == 1 else out[0].reshape(IN, T).numpy()
    # out currently [IN, T] (channel-major); also keep spec/cond channel-major
    spec_cm = spec[0, 0].numpy() if args.n_feats == 1 else spec[0].reshape(IN, T).numpy()
    cond_cm = cond[0].numpy()
    with open(os.path.join(args.out, 'in.bin'), 'wb') as f:
        np.array([T], dtype=np.int32).tofile(f)
        np.array([float(step)], dtype=np.float32).tofile(f)
        np.ascontiguousarray(spec_cm.T).tofile(f)   # (T, IN)
        np.ascontiguousarray(cond_cm.T).tofile(f)   # (T, H)
    with open(os.path.join(args.out, 'ref.bin'), 'wb') as f:
        np.ascontiguousarray(out.T).tofile(f)       # (T, IN)
    print(f'[lynx2 case] {args.out}: T={T} IN={IN} channels={args.channels} '
          f'out range [{out.min():.3f}, {out.max():.3f}]')


if __name__ == '__main__':
    main()

