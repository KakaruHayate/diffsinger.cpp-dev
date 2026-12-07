#!/usr/bin/env python3
"""Export the PC-NSF-HiFiGAN vocoder from the reference checkpoint to ONNX.

Uses the upstream model code that ships with the reference weight package
(`modules/nsf_hifigan`) and the ONNX wrapper layout from
`deployment/modules/nsf_hifigan.py` (mel [1,T,128] + f0 [1,T] -> waveform [1,N]).
"""
import argparse
import json
import os
import sys

import torch
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

WEIGHTS = weights_root()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='artifacts/vocoder')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, WEIGHTS)
    from modules.nsf_hifigan.env import AttrDict
    from modules.nsf_hifigan.models import Generator

    voc_dir = os.path.join(WEIGHTS, 'checkpoints', 'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02')
    cfg = json.load(open(os.path.join(voc_dir, 'config.json')))
    gen = Generator(AttrDict(cfg)).eval()
    ckpt = torch.load(os.path.join(voc_dir, 'model.ckpt'), map_location='cpu', weights_only=False)
    gen.load_state_dict(ckpt['generator'], strict=True)
    gen.remove_weight_norm()

    class Vocoder(torch.nn.Module):
        def __init__(self, g):
            super().__init__()
            self.generator = g

        def forward(self, mel, f0):
            mel = mel.transpose(1, 2)
            return self.generator(mel, f0).squeeze(1)

    model = Vocoder(gen).eval()
    mel = torch.randn((1, 10, 128), dtype=torch.float32)
    f0 = torch.rand((1, 10), dtype=torch.float32) * 200 + 200
    out_path = os.path.join(args.out, 'vocoder.onnx')
    torch.onnx.export(
        model, (mel, f0), out_path,
        input_names=['mel', 'f0'], output_names=['waveform'],
        dynamic_axes={'mel': {1: 'n_frames'}, 'f0': {1: 'n_frames'}, 'waveform': {1: 'n_samples'}},
        opset_version=17, do_constant_folding=True,
    )
    with open(os.path.join(args.out, 'vocoder_config.json'), 'w') as f:
        json.dump(cfg, f, indent=1)
    print('[vocoder] exported', out_path)
    print(json.dumps({k: cfg[k] for k in ('sampling_rate', 'hop_size', 'num_mels', 'mini_nsf',
                                          'upsample_rates', 'upsample_kernel_sizes',
                                          'upsample_initial_channel', 'resblock',
                                          'resblock_kernel_sizes', 'resblock_dilation_sizes',
                                          'pc_aug')}, indent=1))


if __name__ == '__main__':
    main()
