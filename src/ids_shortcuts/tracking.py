"""Reproducibility helpers: seeds, git SHA, config hash, timing, device info."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager

import numpy as np


def set_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (legacy global RNG, for third-party code)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# Paths that runs themselves modify. Changes here don't make a run "dirty",
# otherwise every row after the first appended results.csv row would be.
DIRTY_IGNORE: tuple[str, ...] = ("results",)


def git_info() -> tuple[str, bool]:
    """(sha, dirty). dirty = tracked files changed outside DIRTY_IGNORE.

    Returns ("unknown", False) outside a git checkout.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ".",
                *(f":(top,exclude){p}" for p in DIRTY_IGNORE),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha, bool(status)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def config_hash(cfg_dict: dict) -> str:
    blob = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def device_description(device: str) -> str:
    if device.startswith("cuda"):
        try:
            import torch

            n = torch.cuda.device_count()
            return f"cuda:{n}x{torch.cuda.get_device_name(0)}"
        except Exception:  # pragma: no cover
            return device
    return f"cpu:{platform.processor() or platform.machine()}"


@contextmanager
def timed():
    """with timed() as t: ...  then t["seconds"]."""
    out = {"seconds": float("nan")}
    start = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - start
