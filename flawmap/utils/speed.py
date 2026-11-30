"""Switches for the speed changes of 2026-11-26.

Every change keeps the results the same (bit for bit, or for the realistic view's own training within
the run-to-run noise it already had), and its old path stays for the equivalence checks:
``FLAWMAP_SLOW=all`` or a comma list of names (e.g. ``FLAWMAP_SLOW=c7grid,sizeskip``) runs the old code.

Names: ``c7grid`` (C7's setting choice computes each validation frame's setting-free part once),
``sizeskip`` (the size estimate poses only the passes whose size it uses), ``skipunused`` (reports
nothing reads are not computed: IoU, other face and outline residuals of the size estimate's
preparation, outline residuals of a fitted plate, the outline search a located plate replaces),
``c1hits`` (C1's face samples hand their plate hits to the occlusion test instead of casting the frame
again), ``uco3dread`` (a public video's frames and object masks are read in one pass through the
video, not from its start for every 24 frames or every frame), ``decompcache`` (the texture
decomposition's second round reuses the first round's frames on the chart; a sorted boolean mark
stands in for np.unique), ``detectskip`` (``detect_all`` is not run on the faces whose regions the
multi-view detector replaces), ``evidence1`` (the evidence frames of all defects are decoded in one
pass per recording), ``turnjump`` (the turntable jump C7's choice reads is computed without the
float, hole and blow-up checks it never reads), ``envcount`` (the reflection map's support counts lookups
per frame and texel with ``np.bincount`` instead of sorting all keys), ``parfaces`` (the realistic view
builds two faces in two processes when at least 40 GB of memory is available,
``recon.service.PARALLEL_MIN_GB``), ``gather8`` (colour
samples gather the four neighbours as uint8 before making them float), ``gpusort`` (the per-texel
statistics sort their columns on the GPU), ``c7threads`` (C7's choice scores a frame's settings in
threads).
"""
from __future__ import annotations

import os

# Speed changes of the 2026-11-29 plan that may change results (within the quality gate,
# scripts/timing/gate.py) are tried before they are trusted: off unless ``FLAWMAP_TRY`` names them
# (or "all"). A name leaves this set when it has passed the gate on the baseline inputs, and is then on by
# default like the others.
#   c1gpu    C1's face samples gathered on the GPU and kept there for training (recon/gpu.py)
#   c1early  C1's training stops when its loss on a fixed set of pixels no longer falls
#   c7viewthreads  C7's residual views made in threads while the video is decoded (meant to be exact;
#                  checked with scripts/timing/check_frozen_c1.sh before it leaves this set)
#   c7gpu    C7's choice of settings and turntable test rendered on the GPU (recon/gpu_c7.py; near a tie the
#            numpy renders decide)
#   decompthreads  the decomposition's per-frame work in threads (texture/decompose_par.py; meant to be exact)
#   fusegpu  the decomposition's per-texel fusion on the GPU (texture/gpu_fuse.py; exact in the unit test)
#   samplesgpu  the inspection's colour samples on the GPU (surface/gpu_samples.py)
#   posejac  the drift-and-pose fit's Jacobian computed column by column only where a parameter acts (the
#            same matrix as scipy's 2-point differences; FLAWMAP_CHECK_JAC=1 compares it with scipy's)
#   statsgpu  the per-texel statistics of the colour samples on the GPU (surface/gpu_samples.py; exact)
#   sam2gpu  SAM 2 built once per process and its frames and state kept on the GPU (segment/device_masks.py)
#   c7beta05  C7's beta held at 0.5, only the fade chosen on the validation frames (changes the choice)
#   hitgpu    the silhouettes' half-resolution mask casts make their rays on the GPU (surface/raycast_warp.py; exact)
#   silbatch  the silhouettes' bisection casts of many views in one GPU call (anchor/register.py; exact)
#   locategpu the device locate's footprint and floor-plane samples on the GPU with numpy's arithmetic
#             (anchor/gpu_locate.py, utils/exact_gpu.py), the plane's blurs in threads (exact)
#   rrbox     the footprint's rounded-rectangle fit counts only the rectangle's own square (exact)
#   videoearly the recordings' browser copies made in the background from the start (pipeline.run; the same files)
#   sam2feat  SAM 2's image features kept per frame for both directions and both prompt rounds (segment/device_masks.py)
#   posenb    the joint pose fit's segment rows in one numba loop by numpy's arithmetic (poses/fast_residuals.py)
#   posewarm  the run's pose fit of a pass starts from the size estimate's fit of the same pass (last window only,
#             when the 180-degree twin was clear there; changes the poses slightly)
#   crackline long faint dark curves on the surface colour as a detection channel, a contrario (detect/lines.py)
#   env128    C1's reflection map at 128 x 64 (recon/candidates/plate_fit.py; changes the realistic view)
#   decodesel only the wanted frames leave ffmpeg (select filter) when frames are read by index (io/stray.py; exact)
TRYING = {"c1gpu", "c1early", "c7viewthreads", "c7gpu", "decompthreads", "fusegpu", "samplesgpu", "posejac", "statsgpu", "sam2gpu",
          "c7beta05", "hitgpu", "silbatch", "locategpu", "rrbox", "videoearly", "sam2feat", "posenb", "posewarm", "crackline", "env128", "decodesel"}


def _names(var: str) -> set[str]:
    v = os.environ.get(var, "")
    return {x.strip() for x in v.split(",")} if v else set()


def fast(name: str) -> bool:
    """True unless ``FLAWMAP_SLOW`` asks for the old path of ``name``; a switch still in ``TRYING`` is
    only on when ``FLAWMAP_TRY`` asks for it."""
    slow = _names("FLAWMAP_SLOW")
    if "all" in slow or name in slow:
        return False
    if name in TRYING:
        tr = _names("FLAWMAP_TRY")
        return "all" in tr or name in tr
    return True
