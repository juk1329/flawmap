"""Edits the recorded takes into the demo video: 1920 x 1080, 30 fps, H.264 (yuv420p, faststart).

The page (1920 x 960) is the take's frame painted at each moment; the pointer is drawn where the take
moved it (a press shows a ring, a drag a filled dot under it); the band below the page shows the
take's caption at that moment. A segment can run faster, with a badge saying how long it really took,
zoom on part of the page, hold a frame, or dissolve from the segment before. There are two edits,
one video each: edl_1_request.py (a request from the home page to the shared result) and
edl_2_ipad.py (the team's iPad from the results list).

    ~/anaconda3/bin/python scripts/demo_video/compose.py --edl edl_1_request [--out FILE] [--only I[,J..]] [--preview]

--preview writes half size with a fast encoder; --only renders some segments (by index) to check them.
Output: the edit's OUT under runs/demo_video (two videos: edl_1_request.py, edl_2_ipad.py).
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from overlays import _key, render
from rec import ROOT, VIEW

FPS = 30
W, H = 1920, 1080
PW, PH = VIEW
BAND = H - PH


def ffmpeg() -> str:
    """The ffmpeg that comes with imageio-ffmpeg in the project's environment (libx264)."""
    hits = sorted(glob.glob(str(Path.home() / "anaconda3/envs/env_isaaclab/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")))
    if not hits:
        raise SystemExit("no ffmpeg: install imageio-ffmpeg in env_isaaclab")
    return hits[-1]


def smooth(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


# ---------------------------------------------------------------------- takes
class TakeData:
    def __init__(self, name: str):
        d = json.loads((ROOT / "takes" / name / "take.json").read_text())
        self.name = name
        self.dir = ROOT / "takes" / name / "frames"
        self.ft = d["frames"]
        ev = d["events"]
        self.t0 = next(e["t"] for e in ev if e["kind"] == "start")
        self.t_end = ev[-1]["t"]
        self.marks = {e["name"]: e["t"] for e in ev if e["kind"] == "mark"}
        pos = [(e["t"], e["x"], e["y"]) for e in ev if e["kind"] == "pos"]
        self.pt = [p[0] for p in pos]
        self.pxy = [(p[1], p[2]) for p in pos]
        self.presses, down = [], None
        for e in ev:
            if e["kind"] == "down":
                down = (e["t"], bool(e.get("drag")))
            elif e["kind"] == "up" and down:
                self.presses.append((down[0], e["t"], down[1]))
                down = None
        self.pdown = [p[0] for p in self.presses]
        self.caps = [e for e in ev if e["kind"] == "caption"]
        self.boxes = {e["name"]: e for e in ev if e["kind"] == "box"}
        self.capt = [e["t"] for e in self.caps]
        self.errors = d.get("errors", [])
        self._k, self._img = None, None

    def at(self, ref) -> float:
        """A moment of the take: seconds from its start, a mark name, or (mark, seconds after it)."""
        if isinstance(ref, (int, float)):
            return self.t0 + ref
        if isinstance(ref, (tuple, list)):
            return self.marks[ref[0]] + ref[1]
        if ref == "end":
            return self.t_end
        return self.marks[ref]

    def frame(self, t: float) -> np.ndarray:
        k = max(0, bisect.bisect_right(self.ft, t) - 1)
        if k != self._k:
            self._k, self._img = k, cv2.imread(str(self.dir / f"{k:06d}.jpg"))
        return self._img

    def cursor(self, t: float):
        if not self.pt:
            return None
        k = bisect.bisect_right(self.pt, t) - 1
        if k < 0:
            return self.pxy[0]
        if k + 1 < len(self.pt) and self.pt[k + 1] - self.pt[k] < 0.1:      # inside a glide
            a = (t - self.pt[k]) / (self.pt[k + 1] - self.pt[k])
            (x0, y0), (x1, y1) = self.pxy[k], self.pxy[k + 1]
            return x0 + (x1 - x0) * a, y0 + (y1 - y0) * a
        return self.pxy[k]

    def press(self, t: float):
        k = bisect.bisect_right(self.pdown, t) - 1
        if k < 0:
            return None, 0.0
        td, tu, drag = self.presses[k]
        if drag:
            return ("drag", t - td) if t <= tu else (None, 0.0)
        return ("ring", t - td) if t - td < 0.5 else (None, 0.0)

    def caption(self, t: float) -> dict | None:
        k = bisect.bisect_right(self.capt, t) - 1
        return self.caps[k] if k >= 0 else None


# ---------------------------------------------------------------------- drawing
def make_cursor() -> np.ndarray:
    """An arrow pointer (white, dark outline, soft shadow) as BGRA, hotspot at (3, 3)."""
    s = 4
    pts = [(0, 0), (0, 22.5), (5.4, 17.4), (9.2, 26.2), (12.9, 24.6), (9.2, 16.0), (16.6, 16.0)]
    size = (26, 32)
    poly = [((x + 3) * s, (y + 3) * s) for x, y in pts]
    shadow = Image.new("RGBA", (size[0] * s, size[1] * s), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).polygon([(x + 1.2 * s, y + 2.0 * s) for x, y in poly], fill=(0, 0, 0, 110))
    img = shadow.filter(ImageFilter.GaussianBlur(1.6 * s))
    d = ImageDraw.Draw(img)
    d.polygon(poly, fill=(255, 255, 255, 255))
    d.line(poly + [poly[0]], fill=(24, 27, 31, 255), width=int(1.5 * s), joint="curve")
    img = img.resize(size, Image.LANCZOS)
    a = np.asarray(img).astype(np.float32)
    return np.dstack([a[..., 2], a[..., 1], a[..., 0], a[..., 3]])


CURSOR = None


def blend(dst: np.ndarray, src: np.ndarray, x: int, y: int) -> None:
    """Alpha-blends a BGRA float sprite onto dst at (x, y), clipped."""
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4] / 255.0
    roi = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (roi * (1 - a) + s[..., :3] * a).astype(np.uint8)


def draw_pointer(img: np.ndarray, xy, state, age: float) -> None:
    global CURSOR
    if xy is None:
        return
    if CURSOR is None:
        CURSOR = make_cursor()
    x, y = xy
    if state in ("ring", "drag"):
        r0 = 34
        cx, cy = int(round(x)), int(round(y))
        x0, y0 = max(0, cx - r0), max(0, cy - r0)
        x1, y1 = min(img.shape[1], cx + r0), min(img.shape[0], cy + r0)
        if x1 > x0 and y1 > y0:
            roi = img[y0:y1, x0:x1]
            over = roi.copy()
            c = (cx - x0, cy - y0)
            if state == "ring":
                k = smooth(age / 0.5)
                r, alpha = int(7 + 21 * k), 0.75 * (1 - k)
                cv2.circle(over, c, r, (255, 255, 255), 4, cv2.LINE_AA)
                cv2.circle(over, c, r, (37, 33, 29), 2, cv2.LINE_AA)
            else:
                alpha = 0.55 * smooth(age / 0.15)
                cv2.circle(over, c, 15, (37, 33, 29), -1, cv2.LINE_AA)
                cv2.circle(over, c, 15, (255, 255, 255), 2, cv2.LINE_AA)
            img[y0:y1, x0:x1] = cv2.addWeighted(over, alpha, roi, 1 - alpha, 0)
    blend(img, CURSOR, int(round(x)) - 3, int(round(y)) - 3)


def zoom_at(zoom, t_rel: float):
    """(cx, cy, scale) of the zoom keyframes [(t, cx, cy, s), ...] at t_rel, eased between keys."""
    if not zoom:
        return None
    if t_rel <= zoom[0][0]:
        return zoom[0][1:]
    for (ta, *a), (tb, *b) in zip(zoom, zoom[1:]):
        if t_rel <= tb:
            e = smooth((t_rel - ta) / max(tb - ta, 1e-6))
            return tuple(av + (bv - av) * e for av, bv in zip(a, b))
    return zoom[-1][1:]


def apply_zoom(page: np.ndarray, z, xy):
    if z is None or abs(z[2] - 1.0) < 1e-3:
        return page, xy
    cx, cy, s = z
    cw, ch = PW / s, PH / s
    x0 = min(max(cx - cw / 2, 0), PW - cw)
    y0 = min(max(cy - ch / 2, 0), PH - ch)
    M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
    out = cv2.warpAffine(page, M, (PW, PH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if xy is not None:
        xy = ((xy[0] - x0) * s, (xy[1] - y0) * s)
    return out, xy


# ---------------------------------------------------------------------- edit
class Editor:
    def __init__(self, segments: list[dict], out: Path, preview: bool):
        self.segs = segments
        self.out = out
        self.preview = preview
        self.takes: dict[str, TakeData] = {}
        self.band_imgs: dict[str, np.ndarray] = {}
        self.card_imgs: dict[str, np.ndarray] = {}

    def take(self, name: str) -> TakeData:
        if name not in self.takes:
            self.takes[name] = TakeData(name)
        return self.takes[name]

    # the band shown for a segment at a take moment
    def band_spec(self, seg: dict, tk: TakeData | None, t: float) -> dict:
        cap = seg.get("caption")
        if cap is None and tk is not None:
            c = tk.caption(t)
            cap = {"chapter": c.get("chapter"), "title": c.get("title"), "text": c.get("text")} if c else {}
        spec = {"kind": "band", "chapter": (cap or {}).get("chapter"), "title": (cap or {}).get("title"), "text": (cap or {}).get("text") or "",
                "badge": seg.get("_badge")}
        return spec

    def plan(self, only: list[int] | None = None) -> None:
        """Resolves segment times and collects every band and card to draw."""
        specs = []
        for idx, seg in enumerate(self.segs):
            if only is not None and idx not in only:
                continue
            if "card" in seg:
                specs.append({"kind": "card", **seg["card"]})
                continue
            tk = self.take(seg["take"])
            a, b = tk.at(seg["a"]), tk.at(seg.get("b", seg["a"]))
            seg["_a"], seg["_b"] = a, b
            if "hold" in seg:
                seg["_dur"], seg["_speed"] = seg["hold"], 0.0
            elif "dur" in seg:
                seg["_dur"], seg["_speed"] = seg["dur"], (b - a) / seg["dur"]
            else:
                seg["_speed"] = seg.get("speed", 1.0)
                seg["_dur"] = (b - a) / seg["_speed"]
            if seg.get("zoom"):
                seg["_zoom"] = self.resolve_zoom(seg, tk)
            if seg.get("badge"):
                real = b - a
                seg["_badge"] = seg["badge"].format(real_min=round(real / 60), real_s=round(real),
                                                    total_min=round((b - tk.at(seg.get("since", seg["a"]))) / 60))
            n = max(1, int(round(seg["_dur"] * FPS)))
            for i in range(0, n, 3):
                t = a + (i / FPS) * seg["_speed"]
                specs.append(self.band_spec(seg, tk, t))
            specs.append(self.band_spec(seg, tk, b))
        paths = render(specs)
        for k, p in paths.items():
            img = cv2.imread(str(p))
            if img.shape[1] != W:
                img = cv2.resize(img, (W, img.shape[0] * W // img.shape[1]))
            (self.card_imgs if "card_" in p.name else self.band_imgs)[k] = img

    @staticmethod
    def resolve_zoom(seg: dict, tk: TakeData) -> list[tuple]:
        """Zoom keys as (output seconds, cx, cy, scale). A key is (when, where, scale): when is a take
        moment (mark, (mark, s), seconds from the take start) or ("out", s) in the segment's own time;
        where is (x, y), a box the take noted, or (box, fx, fy)."""
        keys = []
        for when, where, sc in seg["zoom"]:
            t_out = when[1] if isinstance(when, (tuple, list)) and when[0] == "out" else (tk.at(when) - seg["_a"]) / max(seg["_speed"], 1e-9)
            if isinstance(where, str) or (isinstance(where, (tuple, list)) and isinstance(where[0], str)):
                name, fx, fy = (where, 0.5, 0.5) if isinstance(where, str) else where
                b = tk.boxes[name]
                cx, cy = b["x"] + b["w"] * fx, b["y"] + b["h"] * fy
            else:
                cx, cy = where
            keys.append((t_out, cx, cy, sc))
        return sorted(keys)

    def run(self, only: list[int] | None = None) -> Path:
        self.plan(only)
        size = (W // 2, H // 2) if self.preview else (W, H)
        cmd = [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS),
               "-i", "-", "-c:v", "libx264", "-preset", "veryfast" if self.preview else "slow", "-crf", "23" if self.preview else "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.out)]
        enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        last = None                        # the previous frame, for dissolves
        band_prev, band_cur, band_t = None, None, -1.0
        total = 0
        for idx, seg in enumerate(self.segs):
            if only is not None and idx not in only:
                continue
            if "card" in seg:
                n = int(round(seg["dur"] * FPS))
                img = self.card_imgs[_key({"kind": "card", **seg["card"]})]
                tk = None
            else:
                n = max(1, int(round(seg["_dur"] * FPS)))
                tk = self.take(seg["take"])
            xf = int(round(seg.get("xfade", 0.0) * FPS))
            fade_out = int(round(seg.get("fade_out", 0.0) * FPS))
            for i in range(n):
                if tk is None:
                    frame = img.copy()
                else:
                    t = seg["_a"] + (i / FPS) * seg["_speed"]
                    page = tk.frame(t).copy()
                    xy = tk.cursor(t) if not seg.get("no_pointer") else None
                    page, xy = apply_zoom(page, zoom_at(seg.get("_zoom"), i / FPS), xy)
                    state, age = tk.press(t)
                    if seg["_speed"] > 3.0:
                        state = None
                    draw_pointer(page, xy, state, age)
                    spec = self.band_spec(seg, tk, t)
                    key = _key(spec)
                    if key != band_cur:
                        band_prev, band_cur, band_t = band_cur, key, total / FPS
                    band = self.band_imgs[band_cur]
                    age_b = total / FPS - band_t
                    if band_prev is not None and age_b < 0.3 and band_prev in self.band_imgs:
                        band = cv2.addWeighted(band, smooth(age_b / 0.3), self.band_imgs[band_prev], 1 - smooth(age_b / 0.3), 0)
                    frame = np.vstack([page, band])
                if i < xf and last is not None:
                    a = smooth((i + 1) / (xf + 1))
                    frame = cv2.addWeighted(frame, a, last, 1 - a, 0)
                if fade_out and i >= n - fade_out:
                    a = smooth((n - i) / (fade_out + 1))
                    frame = (frame.astype(np.float32) * a).astype(np.uint8)
                out = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if self.preview else frame
                enc.stdin.write(out.tobytes())
                last = frame
                total += 1
        enc.stdin.close()
        enc.wait()
        print(f"{self.out}: {total} frames, {total / FPS:.1f} s")
        for name, tk in self.takes.items():
            if tk.errors:
                print(f"take {name}: {len(tk.errors)} console errors, first: {tk.errors[0][:160]}")
        return self.out


def zoom_in_out(at, where, scale: float, hold: float, ease: float = 0.8) -> list:
    """Zoom keys for an edit: in over ``ease`` s from take moment ``at`` = (mark, s), stay ``hold`` s,
    back out over ``ease`` s; ``where`` is (x, y) or a box the take noted."""
    m, off = at
    return [((m, off), where, 1.0), ((m, off + ease), where, scale), ((m, off + ease + hold), where, scale),
            ((m, off + 2 * ease + hold), where, 1.0)]


def main() -> None:
    import importlib

    ap = argparse.ArgumentParser()
    ap.add_argument("--edl", default="edl_1_request", help="module with SEGMENTS and OUT (edl_1_request, edl_2_ipad)")
    ap.add_argument("--out", type=Path, default=None, help="default: the edit's OUT under runs/demo_video")
    ap.add_argument("--only", default=None, help="segment indices, comma separated")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    only = [int(x) for x in a.only.split(",")] if a.only else None
    edl = importlib.import_module(a.edl)
    segs = [dict(s) for s in edl.SEGMENTS]
    a.out = a.out or ROOT / getattr(edl, "OUT", "flawmap_demo.mp4")
    if only is not None:
        print("segments:", [(i, s.get("take") or "card", s.get("a"), s.get("b")) for i, s in enumerate(segs) if i in only])
    Editor(segs, a.out, a.preview).run(only)


if __name__ == "__main__":
    main()
