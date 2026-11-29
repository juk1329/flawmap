"""``flawmap run --shape mesh``: one recording of an item that is not a plate, inspected on the capture's
own shape (2026-11-26 prototype, CLI only; the service keeps the plate path).

Steps:
1. The keyframes are decoded as for a plate (``pipeline.decode_pass``).
2. The item is located with SAM 2 as for a plate (``anchor.locate.locate_device``). Any footprint of item
   size is accepted, not only a rounded rectangle; its masks and the floor height are what this path uses.
3. The mesh model is built from those masks and the LiDAR (``shape.mesh_model``).
4. The cameras are the recording's own ARKit poses, not refined against the mesh's outline: the plate
   path's joint fit of drift and plate does not apply here.
5. The shared steps run unchanged (``pipeline.process``): colour samples with the mesh's depth test, the
   all-frame decomposition, multi-view detection, evidence, atlas and GLB. Anchor "mesh": no
   symmetric-outline or straight-side suppression; the band's regions are not reported.

The realistic view (C7) assumes flat faces, so it is not built here (research doc 18.7).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..errors import FlawmapError
from ..geometry.transforms import inv_T
from ..utils.logging import add_file_handler, get_logger
from ..utils.timing import Times

log = get_logger("flawmap.mesh")


def any_object(plate) -> bool:
    """The locate step's test for this path: a footprint of item size, whatever its outline."""
    return plate is not None and 30.0 <= plate.length <= 420.0 and plate.width >= 10.0


def run_mesh(p, out: str | Path, keyframes: int = 140, voxel: float = 0.75, progress=None, meta: dict | None = None,
             poses_from: str | Path | None = None) -> dict:
    """Inspect one Stray Scanner pass (``pipeline.PassInput``) on its mesh model; returns the run report.
    ``poses_from``: a finished plate run of the same recording whose drift-corrected keyframe poses
    (``passes/<name>/poses.json``) replace the raw ARKit ones (a diagnosis: shape and drift apart)."""
    from ..anchor.locate import locate_device
    from ..anchor.register import Registration
    from ..pipeline import PreparedPass, _gid, _Stages, decode_pass, process
    from ..poses.align import CapturePoses
    from ..poses.board import BoardSpec
    from ..poses.boardless import T_W_ARK, axes_meeting_point
    from ..segment.device_masks import available, iou_report
    from . import mesh_model

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    add_file_handler(out / "run.log")
    t_start = time.time()
    T = Times()
    stages = _Stages(1, progress)
    if not available():
        raise FlawmapError("DEVICE_NOT_FOUND", "the mesh path needs SAM 2 (torch, sam2, the checkpoint)")
    with T("pre_decode"):
        dec = decode_pass(p, keyframes, BoardSpec.load())
    cap, frames, cams, quality = dec.cap, dec.frames, dec.cams, dec.quality
    if cap.T_ark_cam is None or not cap.has_depth:
        raise FlawmapError("NO_POSE", f"[{p.name}] the mesh path needs ARKit poses and LiDAR depth")
    ids = sorted(frames)
    Tw = {i: T_W_ARK @ cap.T_ark_cam[i] for i in ids}
    pose_mode = "arkit-mesh"
    if poses_from is not None:
        import json

        pj = json.loads((Path(poses_from) / "passes" / p.name / "poses.json").read_text())
        got = {int(k): np.asarray(v["T_world_cam"], float) for k, v in pj["poses"].items()}
        n_got = sum(i in got for i in ids)
        Tw = {i: got.get(i, Tw[i]) for i in ids}
        pose_mode = "plate-fit-mesh"
        log.info(f"[{p.name}]  poses from {poses_from}: {n_got}/{len(ids)} keyframes")
    with T("pre_locate"):
        loc = locate_device(cap, frames, cams, Tw, log=lambda m: log.info(f"[{p.name}]{m}"), accept=any_object)
    if loc is None or not loc.masks:
        raise FlawmapError("DEVICE_NOT_FOUND", f"[{p.name}] SAM 2 found nothing of item size "
                                               f"({(loc.info.get('rounds') if loc else None)})")
    centre = np.asarray(loc.plate.centre_xy if loc.plate is not None else axes_meeting_point([Tw[i] for i in ids])[:2], float)
    with T("pre_mesh"):
        model, T_wcad, minfo = mesh_model.build(cap, cams, Tw, loc.masks, loc.z_floor, centre, p.face_up, voxel=voxel,
                                                log=lambda m: log.info(f"[{p.name}]{m}"))
    mesh_model.save(model, out / "mesh_model.npz")
    T_cad_cam = {i: inv_T(T_wcad) @ Tw[i] for i in ids}
    iou = iou_report(model, loc.masks, cams, T_cad_cam)
    log.info(f"[{p.name}]  mesh silhouette vs SAM 2 masks: IoU p50 {iou['iou_p50']} (p10 {iou['iou_p10']})")
    stages.at("register", 0, 0.5)
    p_i = 0
    info = {_gid(p_i, i): {"pass": p.name, "frame": int(i), "time_s": float(cap.timestamps[i] - cap.timestamps[0])} for i in ids}
    rep = {"name": p.name, "face_up": p.face_up, "root": str(p.root), "n_frames": len(cap), "n_keyframes": len(frames),
           "n_board_poses": 0, "pose_mode": pose_mode, "arkit_vs_board": {}, "undistortion": dec.undist, "colmap": None,
           "located": {k: v for k, v in loc.info.items() if k in ("floor", "start", "hypotheses")},
           "mask_iou": {k: v for k, v in iou.items() if k != "per_frame"},
           "registration": {"T_world_cad": T_wcad, "rounds": [], "median_px": None, "median_mm": None},
           "mesh": minfo, "video": {k: v for k, v in cap.info.items() if k != "ffmpeg_banner"},
           "other_face": {"face": "back" if p.face_up == "screen" else "screen", "use": False, "why": "mesh path: one face"}}
    prep = PreparedPass(p.name, p.face_up, {_gid(p_i, i): frames[i] for i in ids}, {_gid(p_i, i): cams[i] for i in ids},
                        {_gid(p_i, i): T_cad_cam[i] for i in ids}, {_gid(p_i, i): quality[i]["sharpness"] for i in ids}, info,
                        p.root / "rgb.mp4", rep, np.zeros(0), np.zeros(0), pose_mode, p.exclude, ())
    prep._poses = CapturePoses(ids, Tw, {i: ("arkit" if poses_from is None else "plate fit") for i in ids}, {}, T_W_ARK, {"mode": pose_mode})
    prep._reg = Registration(T_wcad, [], {})
    prep._masks = {_gid(p_i, i): m for i, m in loc.masks.items()}
    prep._plate_scale = None
    rep["seconds"] = round(time.time() - t_start, 1)
    T.add("pre_total", time.time() - t_start)
    m = dict(meta or {})
    m.update(shape="mesh", mesh_model="mesh_model.npz")
    return process([prep], model, out, "mesh", stages=stages, t_start=t_start, meta=m, anchor="mesh", timing_pre=T.snapshot())
