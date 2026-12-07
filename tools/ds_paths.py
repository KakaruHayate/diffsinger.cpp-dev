"""Filesystem locations for the reference weights / local test data.

Machine-specific roots are configured through environment variables:

  DS_WEIGHTS_DIR  root of the reference weight package (contains ``checkpoints/`` and
                  ``artifacts/``, e.g. ``DiffSinger-merge-pr-333-mulaw``)
  DS_REPO_ROOT    optional override of this repository root

The scripts raise a clear error when ``DS_WEIGHTS_DIR`` is missing instead of shipping
hard-coded absolute paths.
"""
import os

REPO_ROOT = os.environ.get("DS_REPO_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))


def weights_root():
    p = os.environ.get("DS_WEIGHTS_DIR")
    if not p:
        raise SystemExit("DS_WEIGHTS_DIR is not set (path to the reference weight package root)")
    return p


def artifacts_dir(name):
    return os.path.join(weights_root(), "artifacts", name)


def checkpoints_dir(name=""):
    base = os.path.join(weights_root(), "checkpoints")
    return os.path.join(base, name) if name else base


def repo_path(*parts):
    return os.path.join(REPO_ROOT, *parts)
