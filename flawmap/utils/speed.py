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
builds two faces in two processes when at least 24 GB of memory is available), ``gather8`` (colour
samples gather the four neighbours as uint8 before making them float), ``gpusort`` (the per-texel
statistics sort their columns on the GPU), ``c7threads`` (C7's choice scores a frame's settings in
threads).
"""
from __future__ import annotations

import os


def fast(name: str) -> bool:
    """True unless ``FLAWMAP_SLOW`` asks for the old path of ``name``."""
    v = os.environ.get("FLAWMAP_SLOW", "")
    if not v:
        return True
    names = {x.strip() for x in v.split(",")}
    return not ("all" in names or name in names)
