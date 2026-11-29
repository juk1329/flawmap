"""A contact sheet of a Stray Scanner recording: N frames spread over the video, with frame number
and time, to see what was filmed, which side is up and what it lies on.

    python scripts/diag/contact_sheet.py <recording folder> <out.jpg> [--n 12] [--cols 4] [--width 480]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from flawmap.io.stray import iter_frames, read_stray


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--width", type=int, default=480)
    a = ap.parse_args()
    root = Path(a.root)
    cap = read_stray(root)
    n = len(cap)
    ids = sorted({int(k) for k in np.linspace(0, n - 2, a.n).round()})
    scale = a.width / cap.width
    tiles = []
    for i, img in iter_frames(root / "rgb.mp4", ids, scale=scale):
        t = img[:, :, ::-1].copy()
        ts = cap.timestamps[i] - cap.timestamps[0] if i < len(cap.timestamps) else float("nan")
        cv2.putText(t, f"#{i}  {ts:.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(t, f"#{i}  {ts:.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + a.cols - 1) // a.cols
    sheet = np.full((rows * h, a.cols * w, 3), 255, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, a.cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{root.name}: {n} frames {cap.width}x{cap.height}, {cap.timestamps[-1] - cap.timestamps[0]:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
