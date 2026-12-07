#!/usr/bin/env python3
"""Generate a deterministic duration test case + ONNX reference outputs.

Usage:
  python tools/make_duration_case.py --artifacts <artifacts/1115_duration> --out testdata/case0
Produces: case.bin (engine input), ref.bin (ph_dur float32 + int32 frames), ref.onnx.bin (raw onnx ph_dur)
"""
import argparse
import json
import os

import numpy as np
import onnxruntime as ort


def spread(total, n):
    base, rem = divmod(total, n)
    return np.array([base + (1 if i < rem else 0) for i in range(n)], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True, help="path to artifacts/1115_duration")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-tokens", type=int, default=60)
    ap.add_argument("--n-words", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    T = args.n_tokens
    W = args.n_words
    word_div = spread(T, W).astype(np.int64)          # sum == T
    word_dur = rng.integers(8, 30, W).astype(np.int64)
    tokens = rng.integers(1, 180, T).astype(np.int64)
    languages = np.zeros(T, dtype=np.int64)
    ph_midi = rng.integers(50, 80, T).astype(np.int64)
    spk = np.zeros(384, dtype=np.float32)

    ling = ort.InferenceSession(os.path.join(args.artifacts, "1115_duration.linguistic.onnx"),
                                providers=["CPUExecutionProvider"])
    dur = ort.InferenceSession(os.path.join(args.artifacts, "1115_duration.dur.onnx"),
                               providers=["CPUExecutionProvider"])
    enc, xm = ling.run(None, {
        "tokens": tokens[None], "languages": languages[None],
        "word_div": word_div[None], "word_dur": word_dur[None],
    })
    logits = dur.run(None, {
        "encoder_out": enc, "x_masks": xm, "ph_midi": ph_midi[None],
        "word_div": word_div[None], "word_dur": word_dur[None], "spk_embed": spk[None, None, :],
    })[0][0].astype(np.float32)

    # NOTE: the exported dur.onnx already contains the word-level softmax x word_budget
    # post-processing (the exporter merges modules/duration/predictor.py). Its output is
    # the continuous per-phoneme duration in frames.
    ph_dur = logits.astype(np.float32)
    # sanity: each word's duration sums to its budget
    ph2word = np.repeat(np.arange(1, W + 1), word_div)
    for w in range(1, W + 1):
        idx = np.where(ph2word == w)[0]
        assert abs(float(ph_dur[idx].sum()) - float(word_dur[w - 1])) < 1e-3, \
            f'word {w} budget mismatch: {ph_dur[idx].sum()} vs {word_dur[w-1]}'

    # integer frames: cumsum -> round half-even -> diff
    acc = np.round(np.cumsum(ph_dur)).astype(np.int64)
    frames = np.diff(acc, prepend=0).astype(np.int32)

    with open(os.path.join(args.out, "case.bin"), "wb") as f:
        np.array([T, W], dtype=np.int32).tofile(f)
        tokens.astype(np.int32).tofile(f)
        languages.astype(np.int32).tofile(f)
        word_div.astype(np.int32).tofile(f)
        word_dur.astype(np.int32).tofile(f)
        ph_midi.astype(np.int32).tofile(f)
        spk.astype(np.float32).tofile(f)
    with open(os.path.join(args.out, "ref.bin"), "wb") as f:
        ph_dur.tofile(f)
        frames.tofile(f)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"n_tokens": T, "n_words": W, "word_div": word_div.tolist(),
                   "word_dur": word_dur.tolist()}, f)
    print(f"[case] {args.out}: T={T} W={W}, onnx ph_dur sum={ph_dur.sum():.3f}, frames sum={frames.sum()}")


if __name__ == "__main__":
    main()
