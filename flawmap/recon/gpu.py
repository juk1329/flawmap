"""GPU versions of the realistic view's per-pixel work (2026-11-30, the latency work of the 11-29 plan).

The realistic view (C1, C7) spent most of its time in per-frame numpy: one ray cast per training frame at
960 x 720 and the chart coordinates, normals and view directions of every pixel (``render.PlateRaster``),
then masks and copies (C1's face samples: 0.17-0.20 s a frame). Here the same quantities are computed on
the GPU as torch tensors, by the same expressions in the same order where that is cheap, so the results are
the same or differ only by float rounding (checked by ``scripts/timing/check_face_samples.py``):

- the rays are ``surface.raycast.unit_rays`` in float64, turned to world directions and rounded to float32
  as ``RaycastScene.cast`` does, and go to the same Warp query (``surface/raycast_warp.py``);
- the hit point, chart coordinates (``DeviceModel.surface_coords``), outward normal and unit vector to the
  camera follow ``PlateRaster.hits``;
- the occlusion test follows ``CaptureContext.occluded`` (LiDAR nearer than the plate, opened by a 5 x 5
  square, grown by a 9 x 9 ellipse) with binary morphology as max-pooling and an ellipse convolution, which
  is exact for masks; its PNG cache is written as before so later steps read the same masks.

Only the 3 x 3 matrix products may round differently from numpy's BLAS (fused multiply-add), which moves a
float64 value by about one unit in the last place and almost never changes the float32/float16 it is
stored as. Everything stays behind ``fast("c1gpu")`` (``FLAWMAP_SLOW=c1gpu``: the numpy path) and falls
back to it when CUDA is missing or short of memory.
"""
from __future__ import annotations

import numpy as np

from ..utils.logging import get_logger

log = get_logger("flawmap.recon")


def cuda_ready(name: str = "c1gpu", need_bytes: int = 0) -> bool:
    """``utils.gpu.cuda_ready`` (kept here for the realistic view's callers)."""
    from ..utils.gpu import cuda_ready as ready

    return ready(name, need_bytes)


_KERNEL = None


def _cast_kernel():
    """A Warp kernel like ``raycast_warp._cast_kernel`` from one shared origin (the camera)."""
    global _KERNEL
    if _KERNEL is None:
        import warp as wp

        @wp.kernel
        def cast_from(mesh_id: wp.uint64, origin: wp.vec3, dirs: wp.array(dtype=wp.vec3), t_out: wp.array(dtype=wp.float32),
                      face_out: wp.array(dtype=wp.int32), u_out: wp.array(dtype=wp.float32), v_out: wp.array(dtype=wp.float32)):
            i = wp.tid()
            q = wp.mesh_query_ray(mesh_id, origin, dirs[i], 1.0e7)
            if q.result:
                t_out[i] = q.t
                face_out[i] = q.face
                u_out[i] = q.u
                v_out[i] = q.v
            else:
                t_out[i] = -1.0
                face_out[i] = -1
                u_out[i] = 0.0
                v_out[i] = 0.0

        _KERNEL = cast_from
    return _KERNEL


class GpuPlate:
    """The fitted plate (``DeviceModel``) on the GPU: ``hits`` gives what ``render.PlateRaster.hits`` does,
    as torch tensors on CUDA (float64 geometry)."""

    def __init__(self, model, device: str = "cuda"):
        import torch
        import warp as wp

        wp.init()
        self.model, self.dev = model, device
        mesh = model.mesh
        # the same float32 vertices as RaycastScene's (an identity placement leaves them unchanged)
        self._v = wp.array(np.asarray(mesh.vertices, np.float32), dtype=wp.vec3, device=device)
        self._f = wp.array(np.asarray(mesh.faces, np.int32).ravel(), dtype=wp.int32, device=device)
        self.mesh = wp.Mesh(points=self._v, indices=self._f)
        tri = mesh.vertices[mesh.faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)          # RaycastScene.face_normals_obj
        self.fn = torch.from_numpy(fn).to(device)
        self.faces = torch.from_numpy(np.asarray(mesh.faces, np.int64)).to(device)
        self.vuv = torch.from_numpy(np.asarray(model.vuv, np.float64)).to(device)
        self.vchart = torch.from_numpy(np.asarray(model.vchart, np.int64)).to(device)

    def rays(self, K: np.ndarray, W: int, H: int):
        """``surface.raycast.unit_rays`` for a pinhole ``K`` (float64, row by row): ((H*W, 3), norm)."""
        import torch

        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        x = (torch.arange(0, W, dtype=torch.float64, device=self.dev) - cx) / fx
        y = (torch.arange(0, H, dtype=torch.float64, device=self.dev) - cy) / fy
        nrm = torch.sqrt(((x * x)[None, :] + (y * y)[:, None]) + 1.0)
        d = torch.stack([x[None, :] / nrm, y[:, None] / nrm, 1.0 / nrm], -1)
        return d.reshape(-1, 3), nrm.reshape(-1)

    def hits(self, K: np.ndarray, W: int, H: int, T_cad_cam: np.ndarray) -> dict:
        """Per pixel of a W x H view at ``T_cad_cam`` (camera -> device): hit (bool), chart (int64, -1 where
        missed), uv (mm), point and outward normal (device frame) and unit vector to the camera, all (H, W, ...)."""
        import torch
        import warp as wp

        T = np.asarray(T_cad_cam, float)
        d_unit, _ = self.rays(K, W, H)
        R = torch.from_numpy(T[:3, :3]).to(self.dev)
        o = torch.from_numpy(T[:3, 3]).to(self.dev)
        # d_unit @ R.T, as RaycastScene.cast (written out: the BLAS may fuse multiply-adds, see above)
        d_w = d_unit[:, 0:1] * R[:, 0][None, :] + d_unit[:, 1:2] * R[:, 1][None, :] + d_unit[:, 2:3] * R[:, 2][None, :]
        d32 = d_w.to(torch.float32).contiguous()
        n = d32.shape[0]
        t = torch.empty(n, dtype=torch.float32, device=self.dev)
        face = torch.empty(n, dtype=torch.int32, device=self.dev)
        u = torch.empty(n, dtype=torch.float32, device=self.dev)
        v = torch.empty(n, dtype=torch.float32, device=self.dev)
        o32 = np.asarray(T[:3, 3], np.float32)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
            wp.launch(_cast_kernel(), dim=n, inputs=[self.mesh.id, wp.vec3(*o32.tolist()), wp.from_torch(d32, dtype=wp.vec3),
                                                     wp.from_torch(t), wp.from_torch(face), wp.from_torch(u), wp.from_torch(v)],
                      device=self.dev)
        hit = face >= 0
        # warp: p = u v0 + v v1 + (1 - u - v) v2 -> (b1, b2) = (v, 1 - u - v) in float32 (WarpCaster.cast)
        b1 = v
        b2 = (1.0 - u) - v
        t64 = torch.where(hit, t, torch.zeros_like(t)).to(torch.float64)
        p = o[None, :] + d_w * t64[:, None]                     # identity placement: device frame = world
        f = torch.where(hit, face, torch.zeros_like(face)).long()
        fv = self.faces[f]
        w0 = (1.0 - b1) - b2                                    # float32, as numpy computes 1.0 - b1 - b2
        uv = (w0.double()[:, None] * self.vuv[fv[:, 0]] + b1.double()[:, None] * self.vuv[fv[:, 1]]) + b2.double()[:, None] * self.vuv[fv[:, 2]]
        chart = torch.where(hit, self.vchart[fv[:, 0]], torch.full_like(f, -1))
        nn_ = self.fn[f]
        dc = o[None, :] - p
        nrm = torch.sqrt((dc[:, 0] * dc[:, 0] + dc[:, 1] * dc[:, 1]) + dc[:, 2] * dc[:, 2])
        dc = dc / torch.clamp(nrm, min=1e-9)[:, None]
        flip = ((nn_[:, 0] * dc[:, 0] + nn_[:, 1] * dc[:, 1]) + nn_[:, 2] * dc[:, 2]) < 0
        nn_ = torch.where(flip[:, None], -nn_, nn_)
        shp = (H, W)
        return {"hit": hit.reshape(shp), "chart": chart.reshape(shp), "uv": uv.reshape(shp + (2,)), "point": p.reshape(shp + (3,)),
                "normal": nn_.reshape(shp + (3,)), "to_cam": dc.reshape(shp + (3,)), "t": t.reshape(shp)}


_ELLIPSE9 = None


def occluded_gpu(ctx, i: int, view, h: dict, depth: tuple | None):
    """``CaptureContext.occluded(i)`` from the GPU hits ``h`` of ``view`` and the frame's LiDAR resized to the
    view (``depth`` = (dd, cc) as numpy, cv2 INTER_NEAREST, or None): a (H, W) bool tensor."""
    import cv2
    import torch
    import torch.nn.functional as F

    global _ELLIPSE9
    Hh, Ww = view.H, view.W
    if depth is None:
        return torch.zeros((Hh, Ww), dtype=torch.bool, device=h["hit"].device)
    dd, cc = depth
    dev = h["hit"].device
    T = np.asarray(view.T_cad_cam, float)
    c = torch.from_numpy(T[:3, 3]).to(dev)
    zax = torch.from_numpy(T[:3, 2]).to(dev)
    hit = h["hit"]
    q = torch.nan_to_num(h["point"]) - c
    zp = torch.where(hit, (q[..., 0] * zax[0] + q[..., 1] * zax[1]) + q[..., 2] * zax[2], torch.full_like(q[..., 0], float("inf")))
    ddt = torch.from_numpy(np.ascontiguousarray(dd)).to(dev)
    cct = torch.from_numpy(np.ascontiguousarray(cc)).to(dev)
    bm = int(round(0.06 * min(Ww, Hh)))
    inner = torch.zeros_like(hit)
    inner[bm:-bm, bm:-bm] = True
    zh = torch.where(hit, zp, torch.zeros_like(zp))
    o = hit & inner & (cct >= 2) & (ddt > 0) & (ddt.double() < zh - torch.clamp(0.05 * zh, min=12.0))
    x = o.to(torch.float32)[None, None]
    # MORPH_OPEN with a 5 x 5 square: erode (outside counts as set, cv2's border for erosion), then dilate
    er = 1.0 - F.max_pool2d(1.0 - x, 5, stride=1, padding=2)
    op = F.max_pool2d(er, 5, stride=1, padding=2)
    if _ELLIPSE9 is None:
        _ELLIPSE9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)).astype(np.float32)
    k = torch.from_numpy(_ELLIPSE9).to(dev)[None, None]
    occ = F.conv2d(op, k, padding=4)[0, 0] > 0.5
    return occ
