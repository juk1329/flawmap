"""Small helpers for the GPU ports of 2026-11-30 (the latency work of the 11-29 plan).

- ``cuda_ready``: a GPU path is used only when its speed switch is on (``utils.speed.fast``), CUDA works and
  enough GPU memory is free; otherwise the caller runs its numpy path.
- ``f64_to_f16``: float64 -> float16 rounded once, as numpy's ``astype(np.float16)`` does. Torch's own
  conversion goes through float32 and can round twice (about 1 value in 8,000 then ends one float16 step
  off); here float32 carries the value rounded to odd, which then rounds to the nearest float16 exactly
  (Boldo and Melquiond 2008: round-to-odd with at least two extra bits).
"""
from __future__ import annotations

from .speed import fast


def cuda_ready(name: str, need_bytes: int = 0) -> bool:
    """True when the GPU path ``name`` is switched on, CUDA works and ``need_bytes`` are free on it."""
    if not fast(name):
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        return free_bytes() >= need_bytes
    except Exception:  # pragma: no cover - no torch / broken driver
        return False


def free_bytes() -> int:
    """GPU memory this process can still use: the driver's free memory plus what torch's caching allocator
    holds without using (2026-11-30: an earlier stage's cache made the driver report too little, and the
    texture fuse of a cc53 inspection fell back to numpy twice out of three times)."""
    import torch

    free, _ = torch.cuda.mem_get_info()
    return int(free + max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated()))


def f64_to_f16(x):
    """``x`` (float64 tensor, finite) as float16, rounded to nearest-even once (numpy's ``astype``)."""
    import torch

    f = x.to(torch.float32)
    back = f.to(torch.float64)
    inexact = back != x
    bits = f.view(torch.int32)
    # truncate the magnitude where rounding went up, then set the last bit: x rounded to odd in float32
    bits = torch.where(inexact & (back.abs() > x.abs()), bits - 1, bits)
    bits = torch.where(inexact, bits | 1, bits)
    return bits.view(torch.float32).to(torch.float16)


def release_cache() -> None:
    """Give torch's cached GPU memory back to the driver (2026-11-30). Warp has its own allocator and other jobs
    share the GPU: after the colour samples a cc53 inspection's torch cache held 4.6 GB around 0.7 GB of live
    tensors, and a Warp mesh built next ran out of memory and left the CUDA context broken. Each GPU step of the
    pipeline calls this when it is done."""
    import sys

    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()

