"""The plate path and the mesh prototype on the same recording, side by side.

    python scripts/diag/compare_shape_paths.py <plate run> <mesh run> [<mesh run with plate poses> ...] --out runs/t1126/report/<name>

For each run:
- the shape check of ``shape_diag.py`` (LiDAR minus the model surface, relief, predicted smear, mask IoU);
- the visible face's texture sharpness (gradient energy of the inspection texture on the face chart, a
  blurred texture loses it);
- the decomposition's alignment (frames aligned, ECC shift p50/p90);
- the defects and the coverage.
Writes <out>.json and <out>.jpg (the face textures with the defects drawn, one per run).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def face_texture(run: Path, chart: str):
    b = run / "bundle"
    d = json.loads((b / "defects.json").read_text())
    tex = cv2.imread(str(b / "texture.jpg"))
    ov = cv2.imread(str(b / "defects.png"), cv2.IMREAD_UNCHANGED)
    x0, y0, res = d["atlas"]["charts"][chart][:3]
    W, L = d["device"]["width_mm"], d["device"]["length_mm"]
    w, h = int(np.ceil(W / res)), int(np.ceil(L / res))
    crop = tex[int(y0):int(y0) + h, int(x0):int(x0) + w].copy()
    plain = crop.copy()
    if ov is not None and ov.shape[2] == 4:
        o = ov[int(y0):int(y0) + h, int(x0):int(x0) + w]
        a = o[..., 3:4].astype(np.float32) / 255.0
        crop = (crop * (1 - a) + o[..., :3] * a).astype(np.uint8)
    for df in d["defects"]:
        if df["chart"] != chart:
            continue
        cv2.putText(crop, str(df["id"]), (int(df["unwrap"]["u"] / res) + 8, int(df["unwrap"]["v"] / res)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 255), 3)
    return plain, crop, res, d


def sharpness(img: np.ndarray, res: float) -> float:
    """Mean gradient magnitude (grey levels per mm) over the non-empty texels, at 0.25 mm."""
    k = max(1, int(round(0.25 / res)))
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.erode((g > 3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy) / 8.0 / (res * k)
    return round(float(mag[m].mean()), 3) if m.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    rows, pics = [], []
    for r in a.runs:
        run = Path(r)
        rep = json.loads((run / "run.json").read_text())
        p = rep["passes"][0]
        chart = p["face_up"]
        dg = out.parent / f"{out.name}_diag_{run.name}"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "diag" / "shape_diag.py"), str(run), "--out", str(dg)],
                       capture_output=True, text=True)
        diag = json.loads((dg / "diag.json").read_text()) if (dg / "diag.json").exists() else {}
        plain, drawn, res, d = face_texture(run, chart)
        tex = rep.get("texture", {}).get(chart, {})
        rows.append({"run": run.name, "device": rep.get("device_name"), "pose_mode": p.get("pose_mode"),
                     "mask_iou_p50_p10": [(p.get("mask_iou") or {}).get("iou_p50"), (p.get("mask_iou") or {}).get("iou_p10")],
                     "relief_abs_mm_p90": diag.get("relief_abs_mm_p90"), "share_relief_over_3mm": diag.get("share_inside_relief_over_3mm"),
                     "smear_p90_mm_p50_90": diag.get("smear_p90_mm_p50_90"), "texture_sharpness": sharpness(plain, res),
                     "alignment_rounds": tex.get("rounds"), "defects": len(rep.get("defects", [])), "coverage": (rep.get("coverage") or {}).get("overall"),
                     "inspection_s": (rep.get("timing_s") or {}).get("total")})
        s = 560 / drawn.shape[0]
        pic = cv2.resize(drawn, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.putText(pic, run.name, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(pic, run.name, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        pics.append(pic)
    h = max(x.shape[0] for x in pics)
    pics = [np.vstack([x, np.full((h - x.shape[0], x.shape[1], 3), 255, np.uint8)]) for x in pics]
    cv2.imwrite(str(out.with_suffix(".jpg")), np.hstack(pics), [cv2.IMWRITE_JPEG_QUALITY, 88])
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
