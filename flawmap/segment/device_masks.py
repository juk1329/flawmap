"""Where the device is in each keyframe, independently of the registration (SAM 2 video predictor).

Until now every stage judged itself only by the outline residual, and on a wood floor a board seam
can fit an outline as well as the device edge does: a candidate turned 90 degrees won by 0.01 px,
a COLMAP re-registration ended 1 cm off, and the texture took in floor (iPad, 2026-11-17). A mask
of the device in each frame is an independent check:

* ``device_masks``: SAM 2 tracks the device through the keyframes. It is prompted automatically with
  boxes from a pose that does not come from the registration being checked (the floor-mosaic plate,
  or any pose the caller trusts), on several keyframes, and propagated forwards and backwards.
* ``silhouette`` / ``mask_iou``: the registered model projected into a frame and compared with the
  mask; ``iou_report`` summarises a pass (median, worst frames).
* ``inside``: whether projected texels fall inside the (eroded) mask, so sampling never takes floor
  pixels even when a frame is slightly misregistered.

SAM 2 predicts masks at 256 x 256 internally (about 1 mm per mask pixel for a tablet at 40 cm), so
the masks judge and gate; sub-millimetre edges still come from image edges (``anchor.register``).

Needs ``torch`` (2.7.0+cu128) and Meta's ``sam2`` (github.com/facebookresearch/sam2, Apache-2.0) with
the SAM 2.1 hiera-small checkpoint in ``data/models/sam2.1_hiera_small.pt`` (``docs/project_guide.md``
6.13 says where to get both).
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..geometry.camera import Camera
from ..geometry.transforms import inv_T
from ..surface.raycast import RaycastScene
from ..utils.io import data_root
from ..utils.speed import fast

CHECKPOINT = "models/sam2.1_hiera_small.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"


_MODELS: dict = {}


def _cached(kind: str):
    """SAM 2 built once per process (``sam2gpu``): the video predictor and the image model are kept apart, as
    the video predictor's mask decoder is set up differently."""
    if kind not in _MODELS:
        from sam2.build_sam import build_sam2, build_sam2_video_predictor

        build = build_sam2_video_predictor if kind == "video" else build_sam2
        _MODELS[kind] = build(CONFIG, str(data_root() / CHECKPOINT), device="cuda")
    return _MODELS[kind]


def available() -> bool:
    try:
        import sam2  # noqa: F401
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and (data_root() / CHECKPOINT).exists()


def silhouette(scene: RaycastScene, cam: Camera, T_cad_cam: np.ndarray, scale: float = 0.25) -> np.ndarray:
    """Boolean mask of the model seen from a camera (``T_cad_cam``: camera pose in the model frame),
    at ``scale`` of the frame size."""
    return scene.cast_hit(cam.scaled(scale), T_cad_cam, step=1)


def box_of(mask: np.ndarray, pad: float = 0.04) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    w, h = xs.max() - xs.min(), ys.max() - ys.min()
    return np.array([xs.min() - pad * w, ys.min() - pad * h, xs.max() + pad * w, ys.max() + pad * h], np.float32)


def device_masks(frames: dict[int, np.ndarray], prompt_boxes: dict[int, np.ndarray], max_side: int = 1024,
                 out_scale: float = 0.25, log=print) -> dict[int, np.ndarray]:
    """SAM 2 masks (bool, ``out_scale`` of the frame size: SAM 2 predicts at 256 x 256, and full-size
    masks of two 100-frame passes ran a 32 GB PC into the memory guard) for every frame in
    ``frames`` (time order = key order), prompted with boxes (x0, y0, x1, y1 in full-frame pixels)
    on the frames in ``prompt_boxes``."""
    prompts = {i: {"box": b} for i, b in prompt_boxes.items() if b is not None}
    return track_device(frames, prompts, max_side=max_side, out_scale=out_scale, log=log)


def track_device(frames: dict[int, np.ndarray], prompts: dict[int, dict], max_side: int = 1024, out_scale: float = 0.25,
                 log=print) -> dict[int, np.ndarray]:
    """SAM 2 video masks of one object (the device) for every frame in ``frames`` (time order = key
    order). ``prompts[frame]`` holds any of ``box`` (x0, y0, x1, y1), ``points`` (n, 2) and ``labels``
    (n,: 1 inside the device, 0 outside), all in full-frame pixels, or a ``mask`` (bool, any size).
    Propagated forwards and backwards from the prompted frames; a frame's mask is the union of the
    two directions."""
    import torch

    from ..utils.gpu import free_bytes

    # sam2gpu / sam2feat keep the frames (12.6 MB each at 1024 px), the tracking state and the image features on
    # the GPU, which other jobs share: only with room to spare, and on running out the old path (frames and
    # state on the CPU) runs again (2026-11-30: three RL trainings held 6.5 GB and the cc53 locate ran out)
    room = free_bytes() > len(frames) * 26e6 + 3.0e9 if torch.cuda.is_available() else False
    keep, feat = fast("sam2gpu") and room, fast("sam2feat") and room
    try:
        return _track_device(frames, prompts, max_side, out_scale, log, keep, feat)
    except torch.OutOfMemoryError:
        if not (keep or feat):
            raise
        release()
        log("  sam2: out of GPU memory; again with the frames and state on the CPU")
        return _track_device(frames, prompts, max_side, out_scale, log, False, False)


def _track_device(frames, prompts, max_side, out_scale, log, keep: bool, feat: bool) -> dict[int, np.ndarray]:
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    import hashlib

    ids = sorted(frames)
    h, w = frames[ids[0]].shape[:2]
    s = min(1.0, max_side / max(h, w))
    work = Path(tempfile.mkdtemp(prefix="flawmap_sam2_"))
    restore = None
    try:
        sig = hashlib.sha1()
        for j, i in enumerate(ids):
            img = frames[i] if s == 1.0 else cv2.resize(frames[i], (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            (work / f"{j:05d}.jpg").write_bytes(buf.tobytes())
            sig.update(buf.tobytes())
        # sam2gpu (2026-11-30): one video predictor per process, and the frames and the tracking state kept on
        # the GPU instead of moved to the CPU and back between frames (the same tensors either way)
        predictor = _cached("video") if fast("sam2gpu") else build_sam2_video_predictor(CONFIG, str(data_root() / CHECKPOINT), device="cuda")
        if feat:
            restore = _keep_features(predictor, sig.hexdigest(), keep)
        out: dict[int, np.ndarray] = {}
        n_prompted = 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = predictor.init_state(video_path=str(work), offload_video_to_cpu=not keep, offload_state_to_cpu=not keep)
            pos = {i: j for j, i in enumerate(ids)}
            for i, pr in prompts.items():
                if i not in pos or not pr:
                    continue
                if pr.get("mask") is not None:
                    predictor.add_new_mask(state, frame_idx=pos[i], obj_id=1, mask=np.asarray(pr["mask"], bool))
                    n_prompted += 1
                    continue
                kw = {}
                if pr.get("box") is not None:
                    kw["box"] = np.asarray(pr["box"], np.float32) * s
                if pr.get("points") is not None and len(pr["points"]):
                    kw["points"] = np.asarray(pr["points"], np.float32) * s
                    kw["labels"] = np.asarray(pr["labels"], np.int32)
                if not kw:
                    continue
                predictor.add_new_points_or_box(state, frame_idx=pos[i], obj_id=1, **kw)
                n_prompted += 1
            for reverse in (False, True):
                for j, _, logits in predictor.propagate_in_video(state, reverse=reverse):
                    m = (logits[0, 0] > 0.0).float().cpu().numpy()
                    m = cv2.resize(m, (int(round(w * out_scale)), int(round(h * out_scale))), interpolation=cv2.INTER_LINEAR)
                    i = ids[j]
                    m = m > 0.5
                    out[i] = m if i not in out else (out[i] | m) if reverse else m
            predictor.reset_state(state)
        del state
        if not fast("sam2gpu"):
            del predictor
        torch.cuda.empty_cache()
        log(f"  sam2: masks for {len(out)}/{len(ids)} frames, prompted on {n_prompted}")
        return out
    finally:
        if restore is not None:
            restore()
        shutil.rmtree(work, ignore_errors=True)


_FEATS: dict = {}


def release() -> None:
    """Drops what ``sam2feat`` keeps of a pass (the frames and their image features, a few GB on the GPU);
    the device locate calls it when it is done with a pass."""
    if _FEATS:
        _FEATS.clear()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass


def _keep_features(predictor, key: str, frames_on_gpu: bool = True):
    """``sam2feat`` (2026-11-30): the image encoder's output of every frame kept for the pass, so the
    backward propagation, the prompted frames and the second round of prompts (``anchor.locate``: point
    prompts, then box prompts, on the same keyframes) reuse what the first look at a frame computed. The
    encoder's output depends on the frame alone, and the predictor reads it from the same cache entry it
    would have filled itself; SAM 2 keeps only the latest frame (its ``_get_image_feature``). Kept per frame:
    ``backbone_fpn`` and ``vision_features`` (12.6 MB at 1024 px); the position encodings depend on the
    feature maps' shape only and are kept once (checked equal frame by frame). On the GPU when there is
    room, else in host memory. The store belongs to one set of frames (``key``: the JPEGs' bytes) and is
    dropped for another (``release`` after the locate). Returns the undo."""
    import torch

    from ..utils.gpu import free_bytes

    if _FEATS.get("key") != key:
        _FEATS.clear()
        _FEATS.update(key=key, store={}, pos=None, gpu=free_bytes() > 3.5e9)
    store = _FEATS["store"]
    orig = predictor._get_image_feature

    def get(inference_state, frame_idx, batch_size):
        got = store.get(frame_idx)
        if got is not None and frame_idx not in inference_state["cached_features"]:
            dev = inference_state["device"]
            image = inference_state["images"][frame_idx].to(dev).float().unsqueeze(0)
            fpn, vf = got
            bo = {"backbone_fpn": [t.to(dev) for t in fpn], "vision_pos_enc": list(_FEATS["pos"]), "vision_features": vf.to(dev)}
            inference_state["cached_features"] = {frame_idx: (image, bo)}
        feats = orig(inference_state, frame_idx, batch_size)
        if got is None:
            bo = inference_state["cached_features"][frame_idx][1]
            pos = bo["vision_pos_enc"]
            if _FEATS["pos"] is None:
                _FEATS["pos"] = list(pos)
            elif not all(a is b or (a.shape == b.shape and torch.equal(a, b)) for a, b in zip(_FEATS["pos"], pos)):
                return feats            # another encoding (never seen): this frame is computed again when needed
            mv = (lambda t: t) if _FEATS["gpu"] else (lambda t: t.to("cpu"))
            store[frame_idx] = ([mv(t) for t in bo["backbone_fpn"]], mv(bo["vision_features"]))
        return feats

    predictor._get_image_feature = get
    # the frames as SAM 2 loads them (decoded, resized to 1024 x 1024, normalised), loaded once for the pass
    import sam2.sam2_video_predictor as svp

    load = svp.load_video_frames

    def load_once(*args, **kwargs):
        got = _FEATS.get("frames")
        if got is not None and got[0] == (kwargs.get("offload_video_to_cpu"), kwargs.get("image_size")):
            return got[1]
        res = load(*args, **kwargs)
        if frames_on_gpu:
            _FEATS["frames"] = ((kwargs.get("offload_video_to_cpu"), kwargs.get("image_size")), res)
        return res

    svp.load_video_frames = load_once

    def undo():
        predictor.__dict__.pop("_get_image_feature", None)
        svp.load_video_frames = load

    return undo


def object_hypotheses(frames: dict[int, np.ndarray], points: dict[int, np.ndarray], max_side: int = 1024) -> dict[int, list]:
    """SAM 2's nested answers (part, larger part, whole object) to one positive point per frame:
    ``{frame: [(mask bool at the frame's size, predicted IoU), ...]}``. A single point is ambiguous
    (a point on the iPad's logo gave the logo, 32 x 31 mm, 2026-11-17); the caller picks the
    hypothesis whose size makes sense."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    keep = fast("sam2gpu")
    model = _cached("image") if keep else build_sam2(CONFIG, str(data_root() / CHECKPOINT), device="cuda")
    pred = SAM2ImagePredictor(model)
    out = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, pt in points.items():
            img = frames[i]
            h, w = img.shape[:2]
            s = min(1.0, max_side / max(h, w))
            small = img if s == 1.0 else cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            pred.set_image(small)
            masks, scores, _ = pred.predict(point_coords=np.asarray(pt, np.float32).reshape(1, 2) * s,
                                            point_labels=np.ones(1, np.int32), multimask_output=True)
            out[i] = [(cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0, float(sc))
                      for m, sc in zip(masks, scores)]
    del pred, model
    torch.cuda.empty_cache()
    return out


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def iou_report(model, masks: dict[int, np.ndarray], cams: dict[int, Camera], T_cad_cam: dict[int, np.ndarray],
               scale: float = 0.25) -> dict:
    """IoU of the projected model and the mask per frame, and a summary."""
    scene = RaycastScene(model.mesh, None)
    per = {}
    for i, m in masks.items():
        if i not in T_cad_cam:
            continue
        sil = silhouette(scene, cams[i], T_cad_cam[i], scale)
        per[i] = mask_iou(sil, m)
    v = np.array(list(per.values())) if per else np.zeros(0)
    worst = sorted(per, key=per.get)[:5]
    return {"frames": len(per), "iou_p50": round(float(np.median(v)), 4) if len(v) else None,
            "iou_p10": round(float(np.percentile(v, 10)), 4) if len(v) else None,
            "worst": {int(i): round(per[i], 3) for i in worst}, "per_frame": {int(i): round(x, 4) for i, x in per.items()}}


def inside(mask: np.ndarray, u: np.ndarray, v: np.ndarray, erode_px: int = 0) -> np.ndarray:
    """Whether pixel positions (u, v) fall inside ``mask`` (optionally eroded by ``erode_px``)."""
    m = mask
    if erode_px > 0:
        m = cv2.erode(mask.astype(np.uint8), np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)) > 0
    h, w = m.shape
    ui = np.clip(np.round(u).astype(int), 0, w - 1)
    vi = np.clip(np.round(v).astype(int), 0, h - 1)
    return m[vi, ui]


def mask_lookup(mask: np.ndarray, frame_w: int, frame_h: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Whether full-frame pixel positions (u, v) fall inside a mask of any (smaller) size."""
    h, w = mask.shape
    ui = np.clip(np.floor((u + 0.5) * w / frame_w).astype(int), 0, w - 1)
    vi = np.clip(np.floor((v + 0.5) * h / frame_h).astype(int), 0, h - 1)
    return mask[vi, ui]
