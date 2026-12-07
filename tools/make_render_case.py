#!/usr/bin/env python3
"""Generate an end-to-end render case (duration -> variance -> acoustic input set).

Layout (little endian):
  int32 n_tokens, int32 n_frames, int32 n_words
  int32 tokens[n_tokens], int32 languages[n_tokens], int32 ph_midi[n_tokens]
  int32 word_div[n_words], int32 word_dur[n_words]
  float f0[n_frames], float gender[n_frames], float velocity[n_frames]
  float spk[384]
"""
import argparse
import os

import numpy as np


def spread(total, n, rng, lo=1, hi=8):
    # Random composition of 	otal into n parts, each in [lo, hi]; the remainder loop
    # keeps every part >= lo (a plain d[-1] += remainder can go negative).
    d = np.maximum(rng.integers(lo, hi + 1, n).astype(np.int64), lo)
    diff = total - int(d.sum())
    i = 0
    while diff != 0:
        if diff > 0:
            d[i % n] += 1; diff -= 1
        elif d[i % n] > lo:
            d[i % n] -= 1; diff += 1
        i += 1
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=386)
    ap.add_argument('--words', type=int, default=20)
    ap.add_argument('--ph-per-word', type=float, default=1.6)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    T = args.frames
    W = args.words
    n_tokens = max(W, int(round(W * args.ph_per_word)))
    word_div = spread(n_tokens, W, rng, 1, 4)
    word_dur = spread(T, W, rng, 8, 40)
    tokens = rng.integers(1, 180, n_tokens).astype(np.int64)
    languages = np.zeros(n_tokens, dtype=np.int64)
    ph_midi = rng.integers(50, 78, n_tokens).astype(np.int64)
    # smooth random-walk f0 curve (Hz) with occasional vibrato
    base = rng.uniform(180, 320)
    drift = np.cumsum(rng.normal(0, 0.7, T))
    drift = drift - drift.min()
    f0 = (base + drift * 6 + 6 * np.sin(np.arange(T) * 2 * np.pi / 25.0)).astype(np.float32)
    f0 = np.clip(f0, 90, 500).astype(np.float32)
    gender = np.zeros(T, dtype=np.float32)
    velocity = np.ones(T, dtype=np.float32)
    spk = np.zeros(384, dtype=np.float32)
    with open(os.path.join(args.out, 'render_case.bin'), 'wb') as f:
        np.int32(n_tokens).tofile(f)
        np.int32(T).tofile(f)
        np.int32(W).tofile(f)
        tokens.astype(np.int32).tofile(f)
        languages.astype(np.int32).tofile(f)
        ph_midi.astype(np.int32).tofile(f)
        word_div.astype(np.int32).tofile(f)
        word_dur.astype(np.int32).tofile(f)
        f0.astype(np.float32).tofile(f)
        gender.astype(np.float32).tofile(f)
        velocity.astype(np.float32).tofile(f)
        spk.astype(np.float32).tofile(f)
    print(f'[render case] {args.out}: T={T} W={W} Tph={n_tokens} '
          f'(sum word_div={word_div.sum()}, sum word_dur={word_dur.sum()})')


if __name__ == '__main__':
    main()
