#!/usr/bin/env python3
"""Compare diffsinger-cli duration output with the reference file."""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="directory produced by make_duration_case.py")
    ap.add_argument("--out", required=True, help="engine output bin")
    args = ap.parse_args()

    T = json.load(open(os.path.join(args.ref, "meta.json")))["n_tokens"]
    ref = np.fromfile(os.path.join(args.ref, "ref.bin"), dtype=np.float32, count=T)
    ref_frames = np.fromfile(os.path.join(args.ref, "ref.bin"), dtype=np.int32,
                             offset=T * 4, count=T)
    got = np.fromfile(args.out, dtype=np.float32, count=T)
    got_frames = np.fromfile(args.out, dtype=np.int32, offset=T * 4, count=T)

    diff = np.abs(got - ref)
    denom = np.maximum(np.abs(ref), 1e-6)
    rel = float((diff / denom).max())
    corr = float(np.corrcoef(got, ref)[0, 1])
    print(f"ph_dur : max_abs={diff.max():.6e} max_rel={rel:.3e} corr={corr:.9f}")
    print(f"frames : exact_match={int((got_frames == ref_frames).sum())}/{T}, "
          f"total_ref={int(ref_frames.sum())}, total_got={int(got_frames.sum())}")
    ok = diff.max() < 2e-4 and np.array_equal(got_frames, ref_frames)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
