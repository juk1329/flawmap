"""Wall-clock seconds of named steps, for the run reports (2026-11-26).

Nothing here changes a result: the times only go into ``run.json`` (``timing_s``) and the
realistic view's ``real/index.json`` (``steps_s``). The stage clock of ``pipeline._Stages`` missed
the first part of a run (decoding, SAM 2 location, the size fit: 200-500 s on a real recording),
and the realistic view only had one number per face.
"""
from __future__ import annotations

import sys
import time
from contextlib import contextmanager


def gpu_sync() -> None:
    """Wait for queued GPU work, so its time lands in the step that queued it (2026-11-29: the GPU ports
    queue kernels asynchronously). Only when torch is already loaded and CUDA is in use; no result changes."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def gpu_note(key: str) -> None:
    """With ``FLAWMAP_GPU_LOG`` set: this process's GPU memory after step ``key`` (tensors alive and torch's
    cache), to find what keeps memory between steps (2026-11-30)."""
    import os

    torch = sys.modules.get("torch")
    if os.environ.get("FLAWMAP_GPU_LOG") and torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        import logging

        logging.getLogger("flawmap").info(f"gpu memory after {key}: {torch.cuda.memory_allocated() / 1e9:.2f} GB in tensors, "
                                          f"{torch.cuda.memory_reserved() / 1e9:.2f} GB held")


class Times:
    """Seconds per step name, summed when a step runs more than once."""

    def __init__(self) -> None:
        self.s: dict[str, float] = {}

    @contextmanager
    def __call__(self, key: str):
        gpu_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            gpu_sync()
            self.add(key, time.perf_counter() - t0)
            gpu_note(key)

    def add(self, key: str, seconds: float) -> None:
        self.s[key] = round(self.s.get(key, 0.0) + float(seconds), 2)

    def reset(self) -> None:
        self.s = {}

    def snapshot(self) -> dict[str, float]:
        return dict(self.s)


class _Off:
    """Stands in for ``Times`` where nobody records (same call shape, does nothing)."""

    @contextmanager
    def __call__(self, key: str):
        yield

    def add(self, key: str, seconds: float) -> None:
        pass


OFF = _Off()

# the realistic view's steps: ``recon.service.build_realistic`` resets it for every face and stores
# a copy with the face; the fitting code (C1, C7) adds to it
STEPS = Times()
