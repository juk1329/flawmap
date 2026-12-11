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

# The 2026-11-30 speed changes that give the same results bit for bit, on by default like the ones above
# (``FLAWMAP_SLOW`` turns them off). Each was checked against the old path (scripts/timing/check_*.py, unit
# tests) and in whole inspections: cc53 and ex3 the same as the baseline several times, and the held-out
# inspections of 509e, 6c41, the Galaxy and the iPad's two faces the same:
#   samplesgpu, statsgpu  colour samples and their per-texel statistics on the GPU (surface/gpu_samples.py)
#   decompthreads, fusegpu  the decomposition's per-frame work in threads, its fusion on the GPU
#   posejac   the pose fit's Jacobian column by column only where a parameter acts (scipy's matrix exactly)
#   posenb    the pose fit's residual rows in one numba loop by numpy's arithmetic (poses/fast_residuals.py)
#   hitgpu, silbatch  the silhouettes' mask rays made on the GPU; their bisection casts of many views at once
#   locategpu, rrbox  the device locate's grid projections on the GPU (utils/exact_gpu.py); the rounded-rectangle
#             fit counted in its own square
#   sam2gpu, sam2feat  SAM 2 built once per process; frames, state and image features kept for the pass
#   videoearly the browser copies of the recordings made in the background from the start
#   decodesel only the wanted frames leave ffmpeg when frames are read by index (io/stray.py)
#   c7viewthreads, c7gpu  the realistic view's residual views in threads; its choice of settings and turntable
#             test rendered on the GPU (near a tie the numpy renders decide), the next validation frames rendered
#             while the earlier ones are scored
#   detectthreads  the band's detectors, each face's multi-view detector and the rarity maps side by side (pipeline.process)
#   ransacthreads  the two plane RANSACs of the locate step score their triples in threads (same triples, same order)
#   contourthreads  the silhouettes' contour image steps in threads while the next view is cast on the GPU
#   gradcache  the frame gradients of the pose fits kept per frame array (the last 64) until the poses are done
#   c1gpu     C1's face samples gathered and kept on the GPU, its random pixels drawn there (only their order
#             changes): passed the realism gate (c) on cc53, 6c41 and both ex3 faces, all 45 rows, C1 about ten
#             times faster (2026-11-30)
#   c1early   C1's training stops when its loss on a fixed set of pixels no longer falls: passed the realism
#             gate (c) on two runs of the four faces (mean psnr_g +0.025), C1 a further 4-11 s a face (2026-11-30)
#   realcrack  not a speed change: after the realistic view, hairline cracks and fine scratches looked for again
#             on its residual views (detect.realistic_cracks, 2026-12-01); FLAWMAP_SLOW=realcrack leaves them out
# Every GPU path checks for room first and falls back to its numpy path on any error (the GPU is shared).

# Speed changes of the 2026-11-29 plan that change results (within the quality gate, scripts/timing/gate.py)
# are tried before they are trusted: off unless ``FLAWMAP_TRY`` names them (or "all"). A name leaves this set
# when it has passed the gate on the baseline inputs, and is then on by default like the others.
#   c7beta05  C7's beta held at 0.5, only the fade chosen on the validation frames. Failed the realism gate on
#             two runs: ex3's back C7 hf_ncc 0.1659 against a floor of 0.1665 (2026-11-30)
#   env128    C1's reflection map at 128 x 64 (the 11-29 plan's E4). Failed the realism gate: C1 psnr_g down
#             0.07-0.15 dB on three faces (2026-11-30)
#   c7gainfield  C7's residual views divided by a smooth per-view gain field (8 x 4 cells) instead of one gain (E2).
#             Failed the realism gate: C7 psnr_g down 0.06-0.11 dB on all four faces (2026-11-30)
#   posewarm  the run's pose fit of a pass takes the size estimate's fit of that pass for its last window
#             (after the twin trials, as before), instead of the shorter windows. Failed the gate (camera centres
#             moved 2-7 mm, ex3 lost its scratches): the fit needs its growing windows (2026-11-30)
#   crackline long faint dark curves on the surface colour as a detection channel, a contrario (detect/lines.py;
#             finds the ex3 crack network, but no reliable false-alarm control on the iPad backs yet)
#   lsqqr     the joint pose fit's trust-region SVD from a QR and the SVD of R (poses/lsq_qr.py): the same singular
#             values and vectors, U^T f in the last bits different. Halved the pose preparation, but failed the gate:
#             the 1e-15 differences flipped near-tied decisions (the 180-degree twin of a symmetric plate, the
#             thickness and corner radius of the size estimate) on cc53 and ex3 (2026-11-30)
TRYING = {"c7beta05", "env128", "posewarm", "crackline", "c7gainfield", "lsqqr"}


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
