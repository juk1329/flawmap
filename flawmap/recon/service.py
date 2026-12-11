"""The "실물처럼 보기" (realistic view) of an inspection result: C7 of the candidate comparison,
round 5, which the user picked for the service on 2026-11-19 after the round-4 blind ratings and
the round-5 results.

For each pass of a finished run (one recording each, its own room: recordings are never fused),
C7 is fitted on that recording alone: C1 (the inspection texture with the reflection map measured
from the same recording) plus the real frames' residuals against C1, blended near the directions
they were taken from (``candidates.c7_hybrid``; view choice and blend of round 5 in
``candidates.c2_ulr``). Its browser files go to ``bundle/real/<face>/`` with ``bundle/real/index.json``
listing the faces, and ``bundle/defects.json`` gets ``bundle_version: 2`` and ``realistic``, which the
viewer reads (``web/viewer.js``: the C7 shader of the comparison page, ``web/recon/mesh_hybrid.js``).

The inspection itself is not touched: defects, coverage and the inspection texture come from the
run as it was; the realistic view is a way of looking at the device. Defects are judged on the
inspection texture, so the viewer switches back to it when a defect is picked.

The run is not made with ``--holdout blocks`` (holding a third of the frames out would weaken the
inspection), so the validation frames C7 chooses its settings on are taken here: one 1-second
block in six with guard bands, as in ``eval.heldout``, and no test frames. They are kept out of
C7's own fitting; the inspection texture C1 starts from did see them, the same for every setting
compared. Nothing is scored on them. A recording too short for a validation block (under about
6 s) gets the middle settings (``c2_ulr.FADE_NO_VAL``, ``BETA_NO_VAL``).

Recordings: Stray Scanner captures (ARKit poses as the run corrected them; LiDAR keeps a stand or a
hand out) and public uCO3D phone videos (SfM cameras scaled as the run scaled them; the dataset's
object masks keep the hand out; ``context.Uco3dContext``).

The files show the room the recording was made in (the reflection map and the frames' residuals),
so the server gives them to people with the shared link only when the requester allows it
(``share_env``); the requester always sees them.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ..eval.heldout import Split, block_split
from ..utils.logging import get_logger
from ..utils.speed import fast
from ..utils.timing import STEPS

log = get_logger("flawmap.realistic")

METHOD = "c7-r5"
REAL_DIR = "real"


def service_split(timestamps) -> Split:
    """Validation blocks only (one 1-second block in six, guard bands), no test frames."""
    return block_split(timestamps, test_at=-1, val_at=5)


def _usable_pass(run_dir: Path, p: dict) -> bool:
    """A pass the realistic view can be built for: a Stray Scanner recording (ARKit poses corrected by
    the run), or a public uCO3D video (SfM cameras, scaled by the run)."""
    root = Path(p.get("root") or "")
    pdir = run_dir / "passes" / str(p.get("name"))
    if not (pdir / "registration.json").exists():
        return False
    if str(p.get("source", "")).startswith("uco3d:"):
        return (root / "rgb_video.mp4").exists() and "scale_mm_per_sfm_unit" in (p.get("template") or {})
    return (root / "rgb.mp4").exists() and (pdir / "poses.json").exists()


# memory available (GB) before the faces are built side by side: one face of a long recording took up
# to 21 GB (C1's samples of 200 M pixels, 2026-11-26), so two at once need room for both and the guard's 8 GB
PARALLEL_MIN_GB = 40.0


def _available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def _face_job(run_dir: str, k: int, p: dict, report=None) -> dict:
    """One face of ``build_realistic``: C7 fitted on pass ``k``'s recording and exported to
    ``bundle/real/<face>/``; its decoded frames removed afterwards. ``report(k, fraction)`` is told how far
    it got. Returns ``{"face": record}`` or ``{"failed": record}``."""
    from .candidates.c7_hybrid import C7Hybrid
    from .context import context_for_pass

    run_dir = Path(run_dir)
    work, real = run_dir / "realistic", run_dir / "bundle" / REAL_DIR
    face = p["face_up"]
    report = report or (lambda _k, _f: None)
    t1 = time.time()
    STEPS.reset()
    ctx = None
    try:
        report(k, 0.0)
        with STEPS("frames"):
            ctx = context_for_pass(run_dir, k, work)          # validation blocks: service_split
            ctx.ensure_frames()
        report(k, 0.15)
        cand = C7Hybrid(ctx)
        with STEPS("fit"):
            fit = cand.run_fit()
        report(k, 0.9)
        web = real / face
        if web.exists():
            shutil.rmtree(web)
        with STEPS("export"):
            man = cand.export_web(web)
        log.info(f"realistic view of the {face} ({ctx.rec}): {time.time() - t1:.0f} s, {man.get('web_mb')} MB")
        return {"face": {"face": face, "pass": p["name"], "recording": ctx.rec, "manifest": f"{REAL_DIR}/{face}/manifest.json",
                         "renderer": man["renderer"], "web_mb": man.get("web_mb"), "seconds": round(time.time() - t1, 1),
                         "steps_s": STEPS.snapshot(),
                         "choice": {k2: fit.get(k2) for k2 in ("fade_deg", "beta", "min_view_sep_deg", "turn_jump_every_view", "views")},
                         "frames": {"train": len(ctx.train_frames), "val": len(ctx.val_frames)}}}
    except Exception as e:      # the inspection result stands without it
        log.warning(f"realistic view of the {face} failed: {type(e).__name__}: {e}")
        return {"failed": {"face": face, "pass": p.get("name"), "error": f"{type(e).__name__}: {e}"[:300]}}
    finally:
        # the decoded frames go in any case (only this face's: another may be running beside it)
        if ctx is not None:
            shutil.rmtree(ctx.out / "ctx", ignore_errors=True)
        elif not fast("parfaces"):
            for c in work.glob("*/ctx"):
                shutil.rmtree(c, ignore_errors=True)


def _faces_in_parallel(run_dir: Path, passes: list, progress, workers: int) -> list[dict]:
    """``_face_job`` for every pass in ``workers`` processes (spawned: CUDA is in use), results in the
    passes' order; progress is the faces' mean fraction."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    ctx = mp.get_context("spawn")
    with ctx.Manager() as mgr, ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        q = mgr.Queue()
        futs = [ex.submit(_face_job, str(run_dir), k, p, _Reporter(q)) for k, p in passes]
        frac = {k: 0.0 for k, _ in passes}
        while True:
            done = all(f.done() for f in futs)
            while not q.empty():
                k, f = q.get()
                frac[k] = max(frac[k], f)
            if progress is not None:
                progress("realistic", min(1.0, sum(frac.values()) / len(frac)))
            if done:
                break
            time.sleep(1.0)
        out = []
        for (k, p), f in zip(passes, futs):
            try:
                out.append(f.result())
            except Exception as e:      # the worker itself died (memory guard, CUDA): this face has no view
                log.warning(f"realistic view of the {p.get('face_up')} failed in its process: {type(e).__name__}: {e}")
                out.append({"failed": {"face": p.get("face_up"), "pass": p.get("name"), "error": f"{type(e).__name__}: {e}"[:300]}})
        return out


class _Reporter:
    """A picklable ``report(k, fraction)`` for the face processes (puts on a manager queue)."""

    def __init__(self, q):
        self.q = q

    def __call__(self, k: int, frac: float) -> None:
        self.q.put((k, float(frac)))


def build_realistic(run_dir: str | Path, progress=None, keep_work: bool = False) -> dict:
    """Fit C7 for every pass of ``run_dir`` and add its files to the bundle; returns the index
    written to ``bundle/real/index.json`` (``faces``: one entry per face built). A pass that fails
    is logged and left out; the inspection result stays as it was. The fitting's own folder
    (``run_dir/realistic``: decoded frames, C1 and C7 artifacts, about 130 MB a recording) is removed
    afterwards unless ``keep_work``; the bundle's files are all the viewer needs."""
    run_dir = Path(run_dir)
    rep = json.loads((run_dir / "run.json").read_text())
    bundle = run_dir / "bundle"
    real = bundle / REAL_DIR
    work = run_dir / "realistic"
    passes = [(k, p) for k, p in enumerate(rep.get("passes", [])) if _usable_pass(run_dir, p)]
    faces, failed = [], []
    t0 = time.time()
    # two faces (two recordings) at once when there is memory for both (PARALLEL_MIN_GB: one face's peak
    # is while its samples are gathered): each has its own recording, work folder and bundle/real/<face>,
    # and the shared files are written here afterwards in the passes' order (2026-11-26)
    workers = 2 if (len(passes) >= 2 and fast("parfaces") and _available_gb() >= PARALLEL_MIN_GB) else 1
    if workers > 1:
        results = _faces_in_parallel(run_dir, passes, progress, workers)
    else:
        results = []
        for n, (k, p) in enumerate(passes):
            def report(_k, frac, n=n):
                if progress is not None:
                    progress("realistic", min(1.0, (n + frac) / len(passes)))
            results.append(_face_job(str(run_dir), k, p, report))
            report(k, 1.0)
    for r in results:
        if "face" in r:
            faces.append(r["face"])
        else:
            failed.append(r["failed"])
    index = {"version": 1, "method": METHOD, "faces": faces, "failed": failed, "seconds": round(time.time() - t0, 1),
             "made": time.strftime("%Y-%m-%d %H:%M")}
    if faces:
        real.mkdir(parents=True, exist_ok=True)
        (real / "index.json").write_text(json.dumps(index, indent=1))
        dpath = bundle / "defects.json"
        data = json.loads(dpath.read_text())
        data["bundle_version"] = 2
        data["realistic"] = {"index": f"{REAL_DIR}/index.json", "method": METHOD, "faces": [f["face"] for f in faces]}
        dpath.write_text(json.dumps(data))
    rep["realistic"] = {k2: index[k2] for k2 in ("method", "seconds", "made")} | {
        "faces": [{k2: f[k2] for k2 in ("face", "web_mb", "seconds", "steps_s", "choice")} for f in faces], "failed": failed}
    (run_dir / "run.json").write_text(json.dumps(rep, indent=1))
    if faces and fast("realcrack"):
        # the defects looked for again on the realistic view: hairline cracks and fine scratches glint in its residual
        # views where the inspection's surface colour hardly changes (detect.realistic_cracks, 2026-12-01)
        t1 = time.time()
        try:
            from ..detect.realistic_cracks import add_to_run

            add_to_run(run_dir, faces, work, log=log.info)
        except Exception as e:      # the result stands without it
            log.warning(f"realistic crack check failed: {type(e).__name__}: {e}")
        STEPS.add("realcrack", time.time() - t1)
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return index
