#!/usr/bin/env python3
"""Convert the PC-NSF-HiFiGAN vocoder checkpoint to GGUF (ggml layout).

Tensor layouts (ggml convention):
  Conv1d            torch [Cout, Cin, K]   -> [K, Cin, Cout]
  ConvTranspose1d   torch [Cin, Cout, K]   -> [K, Cout, Cin]   (ggml_conv_transpose_1d)
  bias              torch [Cout]           -> [Cout]
Names keep the torch module paths, e.g. `conv_pre.weight`, `ups.0.weight`,
`resblocks.3.convs1.2.weight`, `source_conv.weight`, `conv_post.weight`.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

WEIGHTS = weights_root()
VOC_DIR = os.path.join(WEIGHTS, 'checkpoints', 'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='models/vocoder')
    ap.add_argument('--dtype', default='f32', choices=['f32', 'f16w'])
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

    from gguf import GGUFWriter
    gw = GGUFWriter(os.path.join(args.out, 'vocoder.gguf'), 'diffsinger')
    gw.add_string('diffsinger.module', 'vocoder')
    gw.add_string('diffsinger.arch', 'pc-nsf-hifigan')

    def store(name, a):
        a = np.ascontiguousarray(a)
        if args.dtype == 'f16w' and a.ndim >= 2 and a.size >= 4096:
            gw.add_tensor(name, a.astype(np.float16))
        else:
            gw.add_tensor(name, a.astype(np.float32))

    sd = gen.state_dict()
    n_conv = 0

    def upsub(wt, st):
        """ConvTranspose1d [Cin,Cout,K] -> sub-pixel conv kernel [M,Cin,Cout*st].

        out[t*st+r] = sum_m W[m] * x[t+m-1] with W[m][:, r*Cout:(r+1)*Cout] = wt[:,:,kk],
        kk = (1-m)*st + r + (K-st)//2 (gsv.cpp export_vocoder_gguf.py recipe, M = 3).
        """
        cin, cout, k = wt.shape
        M = 3
        pad = (k - st) // 2
        out = np.zeros((M, cin, cout * st), dtype=np.float32)
        for m in range(M):
            for r in range(st):
                kk = (1 - m) * st + r + pad
                if 0 <= kk < k:
                    out[m, :, r * cout:(r + 1) * cout] = wt[:, :, kk]
        return out

    ups_strides = cfg['upsample_rates']
    for name, t in sd.items():
        short = name[len('generator.') :] if name.startswith('generator.') else name
        a = t.detach().cpu().numpy()
        if short.startswith('ups.') and short.endswith('.weight'):
            i = int(short.split('.')[1])
            packed = upsub(a.astype(np.float32), ups_strides[i])
            # ggml ne is reversed: emit (Cout*st, Cin, M) so ggml sees [M, Cin, Cout*st]
            store('upsub.' + str(i) + '.weight', np.ascontiguousarray(packed.transpose(2, 1, 0)))
            n_conv += 1
        elif short.startswith('ups.') and short.endswith('.bias'):
            i = int(short.split('.')[1])
            store('upsub.' + str(i) + '.bias', np.tile(a.astype(np.float32), ups_strides[i]))
        else:
            store(short, a)
            if short.endswith('.weight'):
                n_conv += 1
    gw.write_header_to_file()
    gw.write_kv_data_to_file()
    gw.write_tensors_to_file()
    gw.close()

    with open(os.path.join(args.out, 'vocoder_config.json'), 'w') as f:
        json.dump({
            'sampling_rate': cfg['sampling_rate'],
            'hop_size': cfg['hop_size'],
            'num_mels': cfg['num_mels'],
            'mini_nsf': cfg['mini_nsf'],
            'pc_aug': cfg.get('pc_aug', False),
            'source_sr': cfg['sampling_rate'] / np.prod(cfg['upsample_rates'][2:]),
            'upp': int(np.prod(cfg['upsample_rates'][:2])),
            'upsample_rates': cfg['upsample_rates'],
            'upsample_kernel_sizes': cfg['upsample_kernel_sizes'],
            'upsample_initial_channel': cfg['upsample_initial_channel'],
            'resblock': cfg['resblock'],
            'resblock_kernel_sizes': cfg['resblock_kernel_sizes'],
            'resblock_dilation_sizes': cfg['resblock_dilation_sizes'],
        }, f, indent=1)
    print(f'[vocoder] wrote {args.out}: {len(sd)} tensors ({n_conv} convs), dtype={args.dtype}')


if __name__ == '__main__':
    main()
