#!/usr/bin/env python3
"""Convert DiffSinger checkpoints (duration / variance / acoustic) to modular GGUF.

Usage:
  python tools/convert_modules.py --kind duration --ckpt <...> --config <...> --out models/duration_ref
  python tools/convert_modules.py --kind variance --ckpt <...> --config <...> --out models/variance_ref
  python tools/convert_modules.py --kind acoustic --ckpt <...> --config <...> --out models/acoustic_ref

The converter reads the raw PyTorch checkpoint (``model.`` prefix) so DiffSinger itself
does not need to be importable. Conv1d FFN kernels are split into per-tap matrices
because the channel-major graph consumes them as ``mul_mat`` operands.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

try:
    from gguf import GGUFWriter
except ImportError:
    print("pip install gguf", file=sys.stderr)
    sys.exit(2)


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck.get("state_dict", ck)


def should_f16(name, arr, mode):
    if mode != "f16w":
        return False
    if arr.ndim != 2 or arr.shape[0] < 32 or arr.shape[1] < 32:
        return False
    if name.endswith("relative_bias") or "embed" in name:
        return False
    return True


def write_tensor(gw, name, arr, dtype_mode):
    a = np.ascontiguousarray(arr)
    if should_f16(name, a, dtype_mode):
        gw.add_tensor(name, a.astype(np.float16))
    else:
        gw.add_tensor(name, a.astype(np.float32))


def write_conv_taps(gw, name, w, dtype_mode):
    """torch Conv1d [OC, IC, K] -> per-tap [OC, IC] tensors (ggml ne = [IC, OC])."""
    assert w.ndim == 3, (name, w.shape)
    base = name[: -len("weight")] if name.endswith("weight") else name
    for k in range(w.shape[2]):
        write_tensor(gw, base + f"tap{k}.weight", w[:, :, k].numpy(), dtype_mode)


class Writer:
    def __init__(self, path, module, dtype):
        self.gw = GGUFWriter(path, "diffsinger")
        self.gw.add_string("diffsinger.module", module)
        self.gw.add_int32("diffsinger.format_version", 2)
        self.gw.add_string("diffsinger.dtype", dtype)
        self.n = 0
        self.dtype = dtype

    def add(self, name, tensor, split_conv=False, split_dwconv=False):
        w = tensor.detach().float()
        if split_conv:
            write_conv_taps(self.gw, name, w, self.dtype)
            self.n += w.shape[2]
            return
        if split_dwconv:
            # torch depthwise Conv1d [C, 1, K] -> K per-tap [C] vectors, so the graph can
            # apply them with a broadcast multiply on shifted views (no im2col needed).
            assert w.ndim == 3 and w.shape[1] == 1, (name, w.shape)
            base = name[: -len("weight")]
            for k in range(w.shape[2]):
                write_tensor(self.gw, base + f"t{k}", w[:, 0, k].numpy(), self.dtype)
                self.n += 1
            return
        write_tensor(self.gw, name, w.numpy(), self.dtype)
        self.n += 1

    def close(self):
        self.gw.write_header_to_file()
        self.gw.write_kv_data_to_file()
        self.gw.write_tensors_to_file()
        self.gw.close()


def strip_prefix(sd, prefix):
    n = len(prefix)
    return {k[n:]: v for k, v in sd.items() if k.startswith(prefix)}


def write_fs2_encoder(w, sd, prefix, out_prefix):
    """Embedding table + encoder layers of a FastSpeech2-style module (ffn conv split)."""
    for key, t in sd.items():
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix):]
        if rest.startswith("encoder.layers.") and rest.endswith("op.ffn.ffn_1.weight"):
            w.add(out_prefix + rest, t, split_conv=True)
        else:
            w.add(out_prefix + rest, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["duration", "variance", "acoustic", "all"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="f32", choices=["f32", "f16w"])
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sd = load_ckpt(args.ckpt)
    kinds = ["duration", "variance", "acoustic"] if args.kind == "all" else [args.kind]
    for kind in kinds:
        out_dir = args.out if args.kind != "all" else os.path.join(args.out, kind)
        os.makedirs(out_dir, exist_ok=True)
        if kind == "duration":
            conv_duration(out_dir, sd, cfg, args.dtype)
        elif kind == "variance":
            conv_variance(out_dir, sd, cfg, args.dtype)
        elif kind == "acoustic":
            conv_acoustic(out_dir, sd, cfg, args.dtype)
        write_config(out_dir, cfg, kind)


def conv_duration(out, sd, cfg, dtype):
    ling = Writer(os.path.join(out, "linguistic.dur.gguf"), "linguistic", dtype)
    for key, t in sd.items():
        if not key.startswith("model.fs2."):
            continue
        rest = key[len("model."):][len("fs2."):]
        if rest.startswith("dur_predictor.") or rest == "midi_embed.weight":
            continue
        if rest.endswith("op.ffn.ffn_1.weight"):
            ling.add(rest, t, split_conv=True)
        else:
            ling.add(rest, t)
    ling.close()
    dur = Writer(os.path.join(out, "dur.gguf"), "dur", dtype)
    for key, t in sd.items():
        if key.startswith("model.fs2.dur_predictor."):
            dur.add(key[len("model.fs2."):], t)
        elif key == "model.fs2.midi_embed.weight":
            dur.add("midi_embed.weight", t)
    dur.close()
    print(f"[convert] duration: linguistic {ling.n}, dur {dur.n}")


def is_dwconv_key(rest):
    return rest.endswith(".net.2.weight") or rest.endswith(".dwconv.weight")


def conv_variance(out, sd, cfg, dtype):
    ling = Writer(os.path.join(out, "linguistic.var.gguf"), "linguistic", dtype)
    for key, t in sd.items():
        if not key.startswith("model.fs2."):
            continue
        rest = key[len("model."):][len("fs2."):]
        if rest.endswith("op.ffn.ffn_1.weight"):
            ling.add(rest, t, split_conv=True)
        else:
            ling.add(rest, t)
    ling.close()

    pitch = Writer(os.path.join(out, "pitch.gguf"), "pitch", dtype)
    for key, t in sd.items():
        if key.startswith("model.pitch_predictor."):
            rest = key[len("model.pitch_predictor."):]
            pitch.add("pitch_predictor." + rest, t, split_dwconv=is_dwconv_key(rest))
        elif key.startswith("model.melody_encoder."):
            rest = key[len("model.melody_encoder."):]
            if rest.endswith("op.ffn.ffn_1.weight"):
                pitch.add("melody_encoder." + rest, t, split_conv=True)
            else:
                pitch.add("melody_encoder." + rest, t)
    for k in ("model.delta_pitch_embed.weight", "model.delta_pitch_embed.bias",
              "model.pitch_retake_embed.weight"):
        if k in sd:
            pitch.add(k[len("model."):], sd[k])
    pitch.close()

    var = Writer(os.path.join(out, "variance.gguf"), "variance", dtype)
    for key, t in sd.items():
        if key.startswith("model.variance_predictor."):
            rest = key[len("model.variance_predictor."):]
            var.add("variance_predictor." + rest, t, split_dwconv=is_dwconv_key(rest))
        elif key.startswith("model.variance_embeds."):
            var.add(key[len("model."):], t)
        elif key in ("model.pitch_embed.weight", "model.pitch_embed.bias", "model.spk_embed.weight"):
            var.add(key[len("model."):], t)
    var.close()
    print(f"[convert] variance: linguistic {ling.n}, pitch {pitch.n}, variance {var.n}")


def conv_acoustic(out, sd, cfg, dtype):
    ac = Writer(os.path.join(out, "acoustic.gguf"), "acoustic", dtype)
    for key, t in sd.items():
        if not key.startswith("model."):
            continue
        rest = key[len("model."):]
        if rest.startswith("diffusion."):
            # LYNXNet2 conv/dwconv/Linear weights: dwconv kernels are split into taps
            r = rest[len("diffusion."):]
            ac.add(rest, t, split_dwconv=is_dwconv_key(r))
        elif rest.startswith("aux_decoder."):
            r = rest[len("aux_decoder."):]
            split_conv = r.endswith("inconv.weight") or r.endswith("outconv.weight")
            ac.add(rest, t, split_conv=split_conv, split_dwconv=is_dwconv_key(r))
        elif rest.startswith("fs2."):
            r = rest[len("fs2."):]
            if r.startswith("dur_predictor.") or r == "midi_embed.weight":
                continue
            if r.startswith("encoder.layers.") and r.endswith("op.ffn.ffn_1.weight"):
                ac.add("fs2." + r, t, split_conv=True)
            else:
                ac.add("fs2." + r, t)
        elif rest == "spk_embed.weight":
            ac.add(rest, t)
    ac.close()
    print(f"[convert] acoustic: {ac.n} tensors")


def write_config(out, cfg, kind):
    dur_h = cfg.get("dur_prediction_args", {}) or {}
    config = {
        "format": 1,
        "upstream_commit": "51ec5a4",
        "kind": kind,
        "arch": {
            "hidden_size": cfg["hidden_size"],
            "enc_layers": cfg["enc_layers"],
            "enc_ffn_kernel": cfg["enc_ffn_kernel_size"],
            "num_heads": cfg["num_heads"],
            "rope_theta": float(cfg.get("rope_theta", 10000.0)),
            "rope_interleaved": bool(cfg.get("rope_interleaved", False)),
            "use_pos_embed": bool(cfg.get("use_pos_embed", True)),
            "num_lang": cfg.get("num_lang", 4),
            "num_spk": cfg.get("num_spk", 50),
            "cross_lingual_token_idx": [],
        },
        "flags": {
            "use_lang_id": bool(cfg.get("use_lang_id", False)),
            "use_mix_ln": bool(cfg.get("use_mix_ln", False)),
            "mix_ln_layer": cfg.get("mix_ln_layer", []),
            "use_stretch_embed": bool(cfg.get("use_stretch_embed", False)),
            "use_variance_scaling": bool(cfg.get("use_variance_scaling", False)),
            "f0_embed_type": cfg.get("f0_embed_type", "continuous"),
            "use_spk_id": bool(cfg.get("use_spk_id", False)),
            "variance_embed_list": [v for v, on in (
                ("energy", cfg.get("use_energy_embed", False)),
                ("breathiness", cfg.get("use_breathiness_embed", False)),
                ("voicing", cfg.get("use_voicing_embed", False)),
                ("tension", cfg.get("use_tension_embed", False))) if on],
            "variance_prediction_list": [v for v in ("energy", "breathiness", "voicing", "tension")
                                         if cfg.get(f"predict_{v}", False)],
            "use_key_shift_embed": bool(cfg.get("use_key_shift_embed", False)),
            "use_speed_embed": bool(cfg.get("use_speed_embed", False)),
            "use_conditioner_cache": bool(cfg.get("use_conditioner_cache", True)),
            "use_shallow_diffusion": bool(cfg.get("use_shallow_diffusion", False)),
        },
        "duration": {
            "type": "rel" if dur_h.get("arch", "fs2") == "attn" else "abs",
            "hidden_size": dur_h.get("hidden_size", 256),
            "blocks": dur_h.get("dur_num_blocks", 4),
            "heads": dur_h.get("dur_num_heads", 4),
            "radius": dur_h.get("dur_radius", 8),
            "ffn_mult": dur_h.get("dur_ffn_mult", 4),
            "use_pos_embed": True,
            "pos_max": dur_h.get("dur_radius", 8),
        },
        "variance_ranges": {
            "breathiness": {"train": [cfg.get("breathiness_db_min", -96), cfg.get("breathiness_db_max", -20)], "clamp": [-96, 0]},
            "voicing": {"train": [cfg.get("voicing_db_min", -96), 0.0], "clamp": [-96, 0]},
            "tension": {"train": [cfg.get("tension_logit_min", -10), cfg.get("tension_logit_max", 10)], "clamp": [-10, 10]},
        },
        "pitch": {"repeat_bins": cfg.get("pitch_prediction_args", {}).get("repeat_bins", 64),
                  "norm": [cfg.get("pitch_prediction_args", {}).get("pitd_norm_min", -8.0),
                           cfg.get("pitch_prediction_args", {}).get("pitd_norm_max", 8.0)],
                  "clip": [cfg.get("pitch_prediction_args", {}).get("pitd_clip_min", -12.0),
                           cfg.get("pitch_prediction_args", {}).get("pitd_clip_max", 12.0)],
                  "steps_default": cfg.get("sampling_steps", 20),
                  "algorithm": cfg.get("sampling_algorithm", "euler"),
                  "use_expr": True,
                  "use_glide_embed": bool(cfg.get("use_glide_embed", False)),
                  "midi_smooth_width": cfg.get("midi_smooth_width", 0.06),
                  "sample_rate": cfg.get("audio_sample_rate", 44100),
                  "hop_size": cfg.get("hop_size", 512),
                  "melody_encoder": {
                      "hidden_size": cfg.get("melody_encoder_args", {}).get("hidden_size", 128),
                      "layers": cfg.get("melody_encoder_args", {}).get("enc_layers", 4)}},
        "variance": {"total_repeat_bins": cfg.get("variances_prediction_args", {}).get("total_repeat_bins", 72),
                     "features": [v for v in ("energy", "breathiness", "voicing", "tension")
                                  if cfg.get(f"predict_{v}", False)],
                     "steps_default": cfg.get("sampling_steps", 20),
                     "algorithm": cfg.get("sampling_algorithm", "euler"),
                     "t_start": 0.0},
        "acoustic": {"steps_default": 20, "t_start": cfg.get("T_start", 0.4),
                     "time_scale_factor": cfg.get("time_scale_factor", 1000),
                     "diffusion_type": cfg.get("diffusion_type", "ddpm"),
                     "max_depth": cfg.get("max_depth", 0.6),
                     "augmentation": {
                         "shift_range": cfg.get("augmentation_args", {}).get(
                             "random_pitch_shifting", {}).get("range", [-5.0, 5.0]),
                         "speed_range": cfg.get("augmentation_args", {}).get(
                             "random_time_stretching", {}).get("range", [0.5, 2.0])},
                     "aux": {"channels": 512, "layers": 6, "kernel": 7},
                     "spec_min": cfg.get("spec_min"), "spec_max": cfg.get("spec_max"),
                     "cache_dit": {"enable": False, "fn": 8, "threshold": 0.02, "warmup": 8}},
        "variance_steps_default": 10,
        "mel": {
            "sample_rate": cfg.get("audio_sample_rate", 44100),
            "hop_size": cfg.get("hop_size", 512),
            "fft_size": cfg.get("fft_size", 2048),
            "win_size": cfg.get("win_size", 2048),
            "num_mel_bins": cfg.get("audio_num_mel_bins", 128),
            "fmin": cfg.get("fmin", 40),
            "fmax": cfg.get("fmax", 16000),
            "base": cfg.get("mel_base", "e"),
            "scale": "slaney",
        },
    }
    with open(os.path.join(out, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()








