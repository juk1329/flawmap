"""detect.realistic_cracks (2026-12-01): a line that glints in a few residual views at a fixed place is found;
a reflection edge that sweeps across the views and a mark that answers in most views are not."""
import json

import cv2
import numpy as np


def _write_face(tmp_path, n_views=80, H=400, W=200, res=0.25, seed=0):
    rng = np.random.default_rng(seed)
    face = tmp_path / "real" / "back"
    (face / "views").mkdir(parents=True)
    views = []
    rr, cc = np.mgrid[0:H, 0:W]
    for v in range(n_views):
        y = rng.normal(0, 0.004, (H, W)).astype(np.float32)
        # the crack: a thin diagonal line, bright in views 10-13 only (4 of 80: a glint seen in a few views)
        if 10 <= v <= 13:
            on = np.abs((rr - 80) - 1.2 * (cc - 40)) < 0.7
            on &= (cc > 40) & (cc < 120)
            y[on] += 0.25
        # a reflection edge: a bright half-plane whose border moves 6 texels a view
        y[:, : min(W, 20 + 6 * v)][250:350] += 0.15 if v % 2 == 0 else 0.0
        # a mark that answers in most views (print): short bars at the bottom
        if v % 3 != 0:
            for k in range(6):
                y[360:364, 30 + 25 * k: 45 + 25 * k] += 0.2
        rgb = np.clip((0.5 + 0.5 * y) * 255, 0, 255).astype(np.uint8)
        a = np.full((H, W), 255, np.uint8)
        im = np.dstack([rgb, rgb, rgb, a])
        f = f"views/{v:03d}.webp"
        cv2.imwrite(str(face / f), im, [cv2.IMWRITE_WEBP_QUALITY, 100])
        views.append({"file": f, "center_mm": [0, 0, -250]})
    man = {"ulr": {"res_mm": res, "shape": [H, W], "views": views}, "face": {"rect": [0, 0, W * 2.5, H * 2.5]}}
    man["face"]["rect"] = [0, 0, int(W * res / 0.1), int(H * res / 0.1)]
    (face / "manifest.json").write_text(json.dumps(man))
    return face


def test_crack_found_reflection_and_print_not(tmp_path):
    from flawmap.detect import realistic_cracks as rc

    face = _write_face(tmp_path)
    cands, info = rc.find(face, None, None)
    assert info["views"] == 80
    assert len(cands) >= 1
    c = cands[0]
    u, v = c.uv.mean(0)
    # the crack runs from (40, 80) to (120, 176) texels: its middle near (80, 128) texels = (20, 32) mm
    assert abs(u - 20.0) < 4.0 and abs(v - 32.0) < 6.0
    for c in cands:
        uu, vv = c.uv.mean(0)
        assert not (62 <= vv <= 88), "the moving reflection edge was taken"
        assert not (vv >= 88), "the print was taken"
