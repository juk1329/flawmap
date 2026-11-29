"""The team's comparison page (a Claude artifact): every example capture with three panels of models of
it in one device frame, turning together.

- 11-20 team examples (``EXAMPLES``): the service's model before (C0), plain 3D Gaussian splatting (C5a,
  what did not work) and the final method (C7 round 5). The page draws these three panels by default.
- 11-26 new objects (``T1126``; ex2 an opened Nintendo DS Lite, not a plate; ex3 a Galaxy phone): the
  plate path's inspection surface and realistic view, the CLI mesh prototype (``flawmap run --shape
  mesh``), and the realistic view of the code before and after the result-identical speed work. Their
  panels are listed in ``examples.json`` (``panels``; a panel may have ``variants`` the page switches).

    python scripts/team_page/build.py <out_dir>          # e.g. runs/artifact_cmp/site_v2 (published 2026-11-28)

Build into a new folder and publish only what changed against the folder of the version already
published (``publish_plan.py --since``; ``runs/artifact_cmp/site`` holds the 11-20 version).

The page's own files (``site/``) are copied as they are; per example (``data/<id>/``):

- ``geo.glb``, ``tex.jpg`` (+ ``rough.png``): the inspection run's fitted plate and inspection texture,
  shared by the inspection surface (C0) and the realistic view (C7 round 5); ``defects.png``: the
  bundle's defect outlines in the same atlas, drawn over both when "하자 표시" is on, with ``pins`` in
  ``examples.json`` (each defect's centre in metres, 0.6 mm out along its normal);
- ``c7_<face>/`` (``c7base_<face>/``: the code before the speed work): the realistic view of that face
  (manifest, ``env.f16``, ``s.f16``) with its real-frame views packed into one ``views.bin`` (the page
  reads them out by byte range);
- ``mesh_p/``, ``mesh_a/``: the mesh prototype with the plate path's camera poses and with ARKit's
  (model, texture, roughness, defect outlines), moved into the plate run's device frame through both
  runs' ``T_world_cad`` (same recording, same world), so one camera serves both;
- ``gs_<face>.splat`` + ``gs_<face>_sh.bin``: plain 3D Gaussian splatting (C5a) cut to a box around the
  device, in the 32-byte ``.splat`` layout (position, scale, RGBA from the SH base colour, rotation),
  and its view-dependent colour (SH degrees 1–2 above the base, one byte a coefficient; degree 3 is left
  out: 31–33 dB from the full colour at the test views, for 45% less data).
``data/fig/``: report figures for the page's 11-26 section (``runs/t1126/report``).
Binary files are stored as base64 text (``<name>.b64.txt``): the artifact host serves only web types,
and the page's fetch wrapper (``site/js/app.js``) turns them back into bytes under their own names.
``data/examples.json`` lists them with what each shows. The page's copies of the C7 renderer
(``web/recon/``) go to ``js/recon/`` with three.js imported from the CDN's module builds.
"""
import base64
import json
import re
import shutil
import struct
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flawmap.recon.candidates.c5_free_gs import read_ply  # noqa: E402

SITE = Path(__file__).resolve().parent / "site"
GS = Path("runs/artifact_cmp/gs")          # train_gs.py's outputs, one folder a face
OLD_GROUP = "11-20 팀 예시"
NEW_GROUP = "11-26 새 물체"
EXAMPLES = [
    {"id": "ipad", "run": "runs/real_ipad_r5", "title": "아이패드 프로 13\" 은색, 두 면",
     "kind": "실제 촬영 (팀)", "device": "iPad Pro 13\" (실제)", "place": "나무 바닥에 눕힘, 면마다 따로 녹화",
     "gs": {"back": GS / "ipad_back", "screen": GS / "ipad_screen"},
     "look": "뒷면을 정면에서 보면 은색 알루미늄의 부드러운 반사, 화면 쪽은 검은 유리에 비친 방이 보입니다. 기존 모델은 무광 회색 판처럼 보입니다."},
    {"id": "cc53", "run": "runs/svc_check_cc53", "title": "아이패드 뒷면, 눕혀서 찍음",
     "kind": "실제 촬영 (팀)", "device": "iPad Pro 13\" (실제)", "place": "바닥에 눕힘",
     "gs": {"back": Path("runs/compare/cc53da7c23/c5a/artifact")},
     "look": "로고와 카메라 섬 주변 반사를 보세요. 4라운드에서 77°쯤 렌즈 색이 뒤집히던 자리입니다."},
    {"id": "509e", "run": "runs/svc_check_509e", "title": "아이패드 뒷면, 거치대에 세워 찍음",
     "kind": "실제 촬영 (팀)", "device": "iPad Pro 13\" (실제)", "place": "거치대에 약 64° 기울여 세움 (아래 가장자리 일부 가림)",
     "gs": {"back": GS / "509e_back"},          # the older comparison run's frame is flipped: trained again on this run
     "look": "거치대에 가려졌던 아래 가장자리와, 돌릴 때 반사 경계가 건너뛰지 않는지 보세요. 이 녹화만 3° 간격 규칙이 걸렸습니다."},
    {"id": "6c41", "run": "runs/svc_check_6c41", "title": "아이패드 뒷면, 장에 기대 세워 찍음",
     "kind": "실제 촬영 (팀)", "device": "iPad Pro 13\" (실제)", "place": "장에 약 76° 기대 세움, 앞쪽 90°만 찍음",
     "gs": {"back": Path("runs/compare/6c417d24a0/c5a/artifact")},
     "look": "찍지 않은 방향(뒤로 돌렸을 때)에서 반사가 어떻게 채워지는지 보세요."},
    {"id": "synth_dent", "run": "runs/synth_dent", "title": "아이폰 12 블랙, 모서리 찍힘 (가상)",
     "kind": "가상 촬영", "device": "iPhone 12 (가상 렌더)", "place": "가상 바닥, 1.6초",
     "gs": {"back": GS / "synth_dent_back"},
     "look": "아주 짧은 녹화(1.6초, 25프레임)입니다. 검증 구간이 없어 실물처럼 보기는 기본 설정으로 만들었습니다."},
    {"id": "synth_demo", "run": "runs/synth_demo", "title": "아이폰 12 블랙, 두 면 (가상)",
     "kind": "가상 촬영", "device": "iPhone 12 (가상 렌더)", "place": "가상 바닥, 면마다 5.5초",
     "gs": {"back": GS / "synth_demo_back", "screen": GS / "synth_demo_screen"},
     "look": "두 면을 각각 다른 녹화로 만들어 한 모델에 얹었습니다."},
    {"id": "uco3d_59015", "run": "runs/uco3d_59015-27660-21826", "title": "흰색 아이폰, 액정 금 (공개 영상)",
     "kind": "공개 영상 (uCO3D, CC BY 4.0)", "device": "아이폰 (공개 영상, LiDAR 없음)", "place": "검은 천 위, 8.4초",
     "gs": {"screen": GS / "uco3d_59015_screen"},
     "look": "LiDAR와 ARKit 없이 SfM 카메라로 만든 경우입니다. 검은 화면 유리와 금이 간 자리를 보세요. 크기는 폭 71.5 mm로 가정했습니다."},
    {"id": "uco3d_2712", "run": "runs/uco3d_2712-37354-8763", "title": "청록 테두리 휴대폰, 액정 금 (공개 영상)",
     "kind": "공개 영상 (uCO3D, CC BY 4.0)", "device": "휴대폰 (공개 영상, LiDAR 없음)", "place": "나무 판자 위, 18.5초",
     "gs": {"screen": GS / "uco3d_2712_screen"},
     "look": "나무 판자 틈 사이로 찍은 공개 영상입니다. 가우시안 스플래팅은 판자와 휴대폰이 한데 엉깁니다."},
]
# 11-26: the runs behind each new example (runs/t1126/report/README.md lists them)
T1126 = [
    {"id": "ex3", "plate": "runs/t1126_fast_ex3", "base": "runs/t1126_base_ex3_r2", "timing": "ex3"},
    {"id": "ex2_7fff", "plate": "runs/t1126_fast_ex2_7fff", "face": "back", "timing": "ex2_7fff",
     "mesh": {"p": "runs/t1126_mesh2_ex2_7fff_p", "a": "runs/t1126_mesh2_ex2_7fff"}, "pick": "p",
     "shape": "runs/t1126/report/shape2_ex2_7fff.json"},
    {"id": "ex2_15c3", "plate": "runs/t1126_fast_ex2_15c3", "face": "screen", "timing": "ex2_15c3",
     "mesh": {"p": "runs/t1126_mesh2_ex2_15c3_p", "a": "runs/t1126_mesh2_ex2_15c3"}, "pick": "a",
     "shape": "runs/t1126/report/shape2_ex2_15c3.json"},
]
TIMING = Path("runs/t1126/t1126_base_vs_t1126_fast.json")
FIGURES = ["ex3_base_evidence.jpg", "ex2_7fff_base_evidence.jpg", "shape2_ex2_7fff.jpg", "shape2_ex2_15c3.jpg",
           "noise_views_ex2_7fff.jpg"]
C0 = 0.28209479177387814
MAX_SPLATS = 160_000
MARGIN_FRAC = 0.25        # the box kept around the device, as a share of its length
SH_DEGREE = 2             # view-dependent colour kept (the splats were trained with degree 3)
PIN_OUT_MM = 0.6          # a defect's pin sits this far out of the surface along its normal
FACE_KO = {"back": "뒷면", "screen": "화면"}


def write_b64(dst: Path, data: bytes) -> None:
    """``dst`` as base64 text, ``<dst>.b64.txt`` (the page asks for ``dst`` and decodes)."""
    Path(str(dst) + ".b64.txt").write_text(base64.b64encode(data).decode("ascii"))
THREE = "https://cdn.jsdelivr.net/npm/three@0.180.0"
MODULES = ["common.js", "plate_vd.js", "mesh_ulr.js", "mesh_hybrid.js"]


def strip_glb(src: Path, dst: Path, T_mm: np.ndarray | None = None) -> None:
    """The model's geometry only: the GLB's placeholder image, texture and material go (both
    renderers bring their own material, and an embedded image would be decoded for nothing).
    ``T_mm`` (4x4, millimetres) moves the positions into another device frame first."""
    b = src.read_bytes()
    jlen = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jlen])
    off = 20 + jlen
    blen = struct.unpack("<I", b[off:off + 4])[0]
    blob = b[off + 8:off + 8 + blen]
    for k in ("images", "textures", "samplers", "materials"):
        j.pop(k, None)
    used, positions = [], set()
    for m in j["meshes"]:
        for pr in m["primitives"]:
            pr.pop("material", None)
            used += list(pr["attributes"].values()) + ([pr["indices"]] if "indices" in pr else [])
            positions.add(pr["attributes"]["POSITION"])
    views, out = {}, bytearray()
    for a in sorted(set(used)):
        acc = j["accessors"][a]
        v = acc["bufferView"]
        if v not in views:
            bv = j["bufferViews"][v]
            while len(out) % 4:
                out += b"\0"
            views[v] = {**bv, "byteOffset": len(out), "buffer": 0}
            out += blob[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
    order = sorted(views)
    remap = {v: n for n, v in enumerate(order)}
    j["bufferViews"] = [views[v] for v in order]
    for acc in j["accessors"]:
        acc["bufferView"] = remap.get(acc["bufferView"], acc["bufferView"])
    if T_mm is not None:
        R, t = T_mm[:3, :3], T_mm[:3, 3] * 1e-3
        for a in sorted(positions):
            acc = j["accessors"][a]
            bv = j["bufferViews"][acc["bufferView"]]
            assert acc["componentType"] == 5126 and acc["type"] == "VEC3" and bv.get("byteStride", 12) == 12, src
            o, n = bv["byteOffset"] + acc.get("byteOffset", 0), acc["count"]
            p = np.frombuffer(bytes(out[o:o + 12 * n]), dtype="<f4").reshape(n, 3).astype(np.float64)
            q = (p @ R.T + t).astype("<f4")
            out[o:o + 12 * n] = q.tobytes()
            acc["min"], acc["max"] = [float(x) for x in q.min(0)], [float(x) for x in q.max(0)]
    while len(out) % 4:
        out += b"\0"
    j["buffers"] = [{"byteLength": len(out)}]
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(out), 0x004E4942) + bytes(out)
    write_b64(dst, struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


def copy_modules(site: Path) -> None:
    """web/recon's C7 renderer for the page, importing three.js from the CDN (the page has no import map)."""
    d = site / "js" / "recon"
    d.mkdir(parents=True, exist_ok=True)
    for name in MODULES:
        s = Path("web/recon", name).read_text()
        s = s.replace("from 'three';", f"from '{THREE}/+esm';")
        s = re.sub(r"from 'three/addons/([^']+)';", lambda m: f"from '{THREE}/examples/jsm/{m.group(1)}/+esm';", s)
        assert "'three" not in s, name
        (d / name).write_text(s)


def splat_bytes(ply: Path, half: np.ndarray, margin: float) -> tuple[bytes, bytes, dict]:
    """C5a's PLY cut to the device box grown by ``margin`` (metres): the 32-byte .splat records and the
    view-dependent colour (spherical harmonics above the base colour) as one byte a coefficient,
    ``(v / scale) * 127 + 128``. Over ``MAX_SPLATS``, splats on the device (its box + 5 mm) are kept
    first, then the rest by opacity × volume."""
    d = read_ply(ply)
    m = d["means"]
    op = 1.0 / (1.0 + np.exp(-d["opacities"]))
    keep = np.all(np.abs(m) <= half + margin, axis=1) & (op > 0.02)
    idx = np.flatnonzero(keep)
    if len(idx) > MAX_SPLATS:
        near = np.all(np.abs(m[idx]) <= half + 0.005, axis=1)
        rank = op[idx] * np.exp(d["scales"][idx].sum(1)) + near * 1e9
        idx = idx[np.argsort(-rank)[:MAX_SPLATS]]
    sc = np.exp(d["scales"][idx]).astype(np.float32)
    rgb = np.clip(0.5 + C0 * d["sh0"][idx, 0, :], 0, 1)
    rgba = np.concatenate([rgb, op[idx, None]], 1)
    q = d["quats"][idx]
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(idx), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    rec["p"] = m[idx]
    rec["s"] = sc
    rec["c"] = np.clip(np.round(rgba * 255), 0, 255).astype(np.uint8)
    rec["r"] = np.clip(np.round(q * 128 + 128), 0, 255).astype(np.uint8)
    sh = d["shN"][idx][:, : (SH_DEGREE + 1) ** 2 - 1]    # (n, coefficients, rgb)
    scale = float(np.quantile(np.abs(sh), 0.999)) if sh.size else 1.0
    shq = np.clip(np.round(sh / max(scale, 1e-6) * 127 + 128), 0, 255).astype(np.uint8)
    meta = {"splats": len(idx), "splats_trained": len(m), "sh_rest": int(sh.shape[1]), "sh_scale": round(scale, 6)}
    return rec.tobytes(), shq.reshape(len(idx), -1).tobytes(), meta


def pack_views(src: Path, dst: Path, man: dict) -> None:
    """The face's WebP views in one file; the manifest gets each one's byte range."""
    blob, ranges = bytearray(), []
    for v in man["ulr"]["views"]:
        b = (src / v["file"]).read_bytes()
        ranges.append([len(blob), len(b)])
        blob += b
    write_b64(dst / "views.bin", bytes(blob))
    man["ulr"]["pack"] = "views.bin"
    for v, r in zip(man["ulr"]["views"], ranges):
        v["range"] = r


def copy_surface(run: Path, dd: Path, sub: str = "", T_mm: np.ndarray | None = None) -> dict:
    """A run's model (geometry only), inspection texture, roughness (half size) and defect outlines into
    ``dd/<sub>``; returns their paths relative to ``dd``."""
    b = run / "bundle"
    (dd / sub).mkdir(parents=True, exist_ok=True)
    pre = f"{sub}/" if sub else ""
    strip_glb(b / "model.glb", dd / f"{pre}geo.glb", T_mm)
    shutil.copy2(b / "texture.jpg", dd / f"{pre}tex.jpg")
    files = {"model": f"{pre}geo.glb", "texture": f"{pre}tex.jpg"}
    if (b / "roughness.png").exists():
        r = cv2.imread(str(b / "roughness.png"), cv2.IMREAD_UNCHANGED)
        r = cv2.resize(r, (r.shape[1] // 2, r.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dd / f"{pre}rough.png"), r, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        files["roughness"] = f"{pre}rough.png"
    if (b / "defects.png").exists():
        shutil.copy2(b / "defects.png", dd / f"{pre}defects.png")
        files["overlay"] = f"{pre}defects.png"
    return files


def pins(run: Path, T_mm: np.ndarray | None = None) -> list[list[float]]:
    """Each defect's centre (metres, device frame; ``T_mm`` moves it into another one), a little out of
    the surface along its normal."""
    out = []
    for d in json.loads((run / "bundle" / "defects.json").read_text()).get("defects", []):
        c = np.asarray(d["centroid_mm"], float)
        n = np.asarray(d.get("normal") or [0, 0, 0], float)
        p = c + PIN_OUT_MM * n / max(np.linalg.norm(n), 1e-9)
        if T_mm is not None:
            p = T_mm[:3, :3] @ p + T_mm[:3, 3]
        out.append([round(float(x) * 1e-3, 6) for x in p])
    return out


def add_c7(run: Path, dd: Path, prefix: str, tex: bytes) -> list[dict]:
    """The run's realistic view, one folder a face (``<prefix>_<face>/``), on the example's ``geo.glb``;
    the face's own texture is kept when it differs from the example's ``tex.jpg`` (``tex``)."""
    b = run / "bundle"
    real = json.loads((b / "real" / "index.json").read_text())
    faces = []
    for f in real["faces"]:
        face = f["face"]
        src = b / "real" / face
        man = json.loads((src / "manifest.json").read_text())
        same_tex = (src / "texture.jpg").read_bytes() == tex
        fd = dd / f"{prefix}_{face}"
        fd.mkdir(exist_ok=True)
        for k in ("s", "env"):
            write_b64(fd / man["srm"][k], (src / man["srm"][k]).read_bytes())
        man["files"] = {"model": "../geo.glb", "texture": "../tex.jpg" if same_tex else "texture.jpg"}
        if not same_tex:
            shutil.copy2(src / "texture.jpg", fd / "texture.jpg")
        pack_views(src, fd, man)
        (fd / "manifest.json").write_text(json.dumps(man))
        faces.append({"face": face, "c7": f"{prefix}_{face}/manifest.json", "choice": f["choice"], "frames": f["frames"],
                      "seconds": f["seconds"], "views": len(man["ulr"]["views"]), "active": len(man["ulr"].get("active_views", [])),
                      "recording": f.get("recording")})
    return faces


def build_old(data: Path, ex: dict) -> dict:
    """One 11-20 example: C0, C5a and C7 (the page's default three panels)."""
    run = Path(ex["run"])
    b = run / "bundle"
    dd = data / ex["id"]
    dd.mkdir(exist_ok=True)
    files = copy_surface(run, dd)
    defects = json.loads((b / "defects.json").read_text())
    rep = json.loads((run / "run.json").read_text())
    dev = defects["device"]
    half = np.array([dev["width_mm"], dev["length_mm"], dev["thickness_mm"]]) * 0.5e-3
    faces = add_c7(run, dd, "c7", (b / "texture.jpg").read_bytes())
    for f in faces:
        face = f["face"]
        gs = None
        gdir = ex["gs"].get(face)
        ply = (gdir / "artifact" / "splat.ply") if gdir and (gdir / "artifact" / "splat.ply").exists() else (gdir / "splat.ply" if gdir else None)
        if ply and ply.exists():
            bts, shb, meta = splat_bytes(ply, half, margin=MARGIN_FRAC * float(half[:2].max() * 2))
            write_b64(dd / f"gs_{face}.splat", bts)
            write_b64(dd / f"gs_{face}_sh.bin", shb)
            gs = {"file": f"gs_{face}.splat", "sh": f"gs_{face}_sh.bin", **meta}
        p = next((q for q in rep["passes"] if q["face_up"] == face), {})
        f.update({"gs": gs, "pass_frames": p.get("n_frames")})
    print(ex["id"], [(f["face"], f["views"], bool(f["gs"]), f["gs"]["splats"] if f["gs"] else 0) for f in faces], flush=True)
    return {**{k: ex[k] for k in ("id", "title", "kind", "device", "place", "look")}, "group": OLD_GROUP,
            "size_mm": [round(dev["length_mm"], 1), round(dev["width_mm"], 1), round(dev["thickness_mm"], 1)],
            "files": files, "faces": faces, "defects": len(defects.get("defects", [])), "pins": pins(run)}


# ------------------------------------------------------------------ 11-26 examples
def r1(x: float, nd: int = 1) -> str:
    """``x`` rounded half up (the research doc's tables round that way: 2.15 -> 2.2)."""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def dims(dev: dict) -> str:
    return f"{r1(dev['length_mm'])} × {r1(dev['width_mm'])} × {r1(dev['thickness_mm'])} mm"


def defect_text(defects: list[dict]) -> str:
    """"13곳 (흠집 13; 확신 낮음 13)" style counts."""
    if not defects:
        return "0곳"
    kinds = Counter(d.get("label_ko", d.get("type")) for d in defects)
    conf = Counter(d.get("confidence") for d in defects)
    ko = {"low": "낮음", "medium": "중간", "high": "높음"}
    c = ", ".join(f"{ko.get(k, k)} {conf[k]}" for k in ("high", "medium", "low") if conf.get(k))
    return f"{len(defects)}곳 ({', '.join(f'{k} {v}' for k, v in kinds.most_common())}; 확신 {c})"


def c7_line(f: dict) -> str:
    c = f.get("choice") or {}
    sep = (f"거의 같은 방향의 사진을 3° 간격으로 줄임 (모든 사진으로는 회전 튐 {c.get('turn_jump_every_view')}배)" if c.get("min_view_sep_deg")
           else f"사진 {f.get('active') or f.get('views')}장 모두 사용 (회전 튐 {c.get('turn_jump_every_view')}배)")
    val = f"검증 프레임 {f['frames']['val']}장으로 고름" if f.get("frames", {}).get("val") else "녹화가 짧아 검증 구간이 없어 기본값"
    fade = "–".join(r1(x, 0) for x in (c.get("fade_deg") or []))
    beta = c.get("beta")
    beta = int(beta) if isinstance(beta, float) and beta.is_integer() else beta
    return (f"학습 프레임 {f.get('frames', {}).get('train', '?')}장, {sep}. 설정 fade {fade}°, β {beta} ({val}). "
            f"만드는 데 {r1(f.get('seconds') or 0, 0)}초.")


def frame_change(plate_run: Path, mesh_run: Path, face: str) -> np.ndarray:
    """Mesh run's device frame -> plate run's (mm): both runs' ``T_world_cad`` of the same recording."""
    Tp = np.asarray(json.loads((plate_run / "passes" / face / "registration.json").read_text())["T_world_cad"], float)
    Tm = np.asarray(json.loads((mesh_run / "passes" / face / "registration.json").read_text())["T_world_cad"], float)
    return np.linalg.inv(Tp) @ Tm


def build_ex3(data: Path, cfg: dict, timing: dict) -> dict:
    plate, base = Path(cfg["plate"]), Path(cfg["base"])
    dd = data / cfg["id"]
    dd.mkdir(exist_ok=True)
    files = copy_surface(plate, dd)
    d = json.loads((plate / "bundle" / "defects.json").read_text())
    dev, defects = d["device"], d.get("defects", [])
    tex = (plate / "bundle" / "texture.jpg").read_bytes()
    fast = add_c7(plate, dd, "c7", tex)
    old = add_c7(base, dd, "c7base", tex)
    t = timing[cfg["timing"]]
    tb, tn, chk = t["base"], t["new"], t["check"]["realistic"]
    noise = (t.get("noise") or {}).get("realistic") or {}
    pin = pins(plate)
    by_part = Counter(x["part"] for x in defects)
    overlay = {"model": files["model"], "overlay": files["overlay"]}
    panels = [
        {"kind": "surface", "tone": "old", "chip": "검사용 표면", "title": "검사용 표면 (판 경로)",
         "text": "반사를 걷어 낸 표면 색을 촬영본에서 잰 판에 입히고 가짜 방 조명으로 비췄습니다. 하자는 이 표면에서 찾습니다. "
                 "검사 결과는 개선 전과 뒤가 비트까지 같습니다.",
         "files": files, "pins": pin},
        {"kind": "c7", "tone": "final", "chip": "개선 전 코드", "title": "실물처럼 보기, 개선 전 코드",
         "text": f"11-26 속도 개선 전 코드로 만든 C7입니다. 이 녹화를 끝까지 처리하는 데 {r1(tb['total_s'] / 60)}분"
                 f"(검사 {r1(tb['inspection_s'], 0)}초, 실물처럼 보기 {r1(tb['realistic_s'], 0)}초) 걸렸습니다.",
         "faces": [{"face": f["face"], "c7": f["c7"]} for f in old], "files": overlay, "pins": pin},
        {"kind": "c7", "tone": "final", "chip": "개선 뒤 코드", "title": "실물처럼 보기, 개선 뒤 코드 (지금 서비스)",
         "text": f"지금 서비스 코드로 만든 C7입니다. {r1(tn['total_s'] / 60)}분(검사 {r1(tn['inspection_s'], 0)}초, 실물처럼 보기 "
                 f"{r1(tn['realistic_s'], 0)}초)으로 {t['ratio']}배 빨라졌습니다. 면마다 고른 설정은 같고, 시점 그림의 차이(PSNR 최소 "
                 f"{chk['psnr_min_db']} dB, 중앙 {chk['psnr_median_db']} dB)는 같은 코드를 두 번 돌린 차이({noise.get('psnr_min_db')} / "
                 f"{noise.get('psnr_median_db')} dB)와 같은 수준입니다.",
         "faces": [{"face": f["face"], "c7": f["c7"]} for f in fast], "files": overlay, "pins": pin},
    ]
    items = ([[f"{FACE_KO[f['face']]}, 개선 전", c7_line(f)] for f in old] + [[f"{FACE_KO[f['face']]}, 개선 뒤", c7_line(f)] for f in fast])
    print(cfg["id"], [(f["face"], f["views"]) for f in fast], [(f["face"], f["views"]) for f in old], flush=True)
    return {
        "id": cfg["id"], "group": NEW_GROUP, "title": "갤럭시, 두 면 (ex3)", "kind": "실제 촬영 (11-26)",
        "device": "갤럭시 노트20 울트라 계열 (실제)", "place": "바닥에 눕힘, 면마다 따로 녹화",
        "look": "가운데(개선 전 코드)와 오른쪽(개선 뒤 코드)은 같은 녹화로 만든 실물처럼 보기입니다. 함께 돌리며 차이가 보이는지 보세요. "
                f"‘하자 표시’를 켜면 하자 후보 {len(defects)}곳이 나옵니다. 대부분 둥글게 휜 유리 가장자리에 있습니다.",
        "size_mm": [round(dev["length_mm"], 1), round(dev["width_mm"], 1), round(dev["thickness_mm"], 1)],
        "faces": [{"face": f["face"]} for f in fast], "defects": len(defects), "panels": panels,
        "facts": [
            ["녹화", "뒷면 153d2321b1 (28.6초, 1,216프레임), 화면 2b0e36c476 (29.3초, 1,394프레임)"],
            ["놓인 상태", "바닥에 눕힘, 면마다 따로 녹화, 19–27 cm 거리"],
            ["잰 크기", f"{dims(dev)} (실제 164.8 × 77.2 × 8.1 mm, 두께는 재지 못함)"],
            ["찾은 하자", f"{defect_text(defects)}, 뒷면 {by_part.get('back', 0)}, 화면 {by_part.get('screen', 0)}"],
            ["처리 시간", f"{r1(tb['total_s'] / 60)}분 → {r1(tn['total_s'] / 60)}분 ({t['ratio']}배), 검사 결과는 비트까지 같음"],
        ],
        "items": items,
    }


DS_TEXT = {
    "ex2_7fff": {
        "title": "닌텐도 DS Lite 뒷면 (ex2)",
        "place": "펼쳐서 뒷면이 위로. 두 판이 경첩에서 약 155°로 꺾인 V자, 손목 끈 달림",
        "rec": "7fffde64f6 (24.9초, 1,496프레임), 14–24 cm 거리",
        "plate": "실제 표면이 판에서 최대 10 mm쯤 떨어져, 시점마다 다른 자리가 같은 텍셀에 겹칩니다. 그래서 경첩 띠가 번지고, "
                 "하자 {n}곳 가운데 4곳은 경첩 구조, 1곳은 손목 끈의 인쇄입니다.",
        "look": "‘옆에서’로 보면 차이가 가장 큽니다. 판 경로는 경첩 쪽까지 납작한 판이고, 메시 시제품은 경첩 쪽이 약 24 mm 솟고 "
                "두 판이 V자로 꺾입니다. 정면에서는 뒷면 라벨 글자가 메시 쪽에서 더 또렷합니다. 메시 패널 아래에서 카메라 자세를 바꿔 볼 수 있습니다.",
        "mesh": {
            "p": "SAM 2 마스크로 깎은 껍질에서 LiDAR가 꿰뚫어 본 곳을 비워 메시를 만들고, 판 경로와 같은 검사 단계를 돌렸습니다. "
                 "카메라 자세는 판 경로가 고친 것을 썼습니다. 하자 {n}곳. 실물처럼 보기는 아직 만들지 않습니다.",
            "a": "같은 방법에 ARKit 카메라 자세를 그대로 썼습니다. 모양은 거의 같지만 시점 사이가 몇 mm 어긋나 하자 후보가 {n}곳으로 늘고 "
                 "경첩 띠에 몰립니다. 메시 윤곽으로 이 흔들림을 고치는 단계가 다음 일입니다.",
        },
    },
    "ex2_15c3": {
        "title": "닌텐도 DS Lite 화면 쪽 (ex2)",
        "place": "펼쳐서 화면이 위로 (V자의 골이 위를 봄)",
        "rec": "15c3c201e0 (40.6초, 2,434프레임, 2.3바퀴), 16–25 cm 거리",
        "plate": "판 윤곽에 맞추려고 카메라 궤적을 최대 16.9 mm / 12.6° 휘었는데도, 프레임의 10%는 마스크와 겹침(IoU)이 {iou} 아래입니다. "
                 "화면 쪽 버튼이 이중으로 겹치고, 하자 {n}곳은 모두 경첩 띠 언저리입니다.",
        "look": "화면 쪽은 메시 시제품도 아직 믿을 수 없습니다. 메시를 돌려 보면 위 덮개에 빈 곳과 들뜬 곳이 있습니다. "
                "유리 화면에서 LiDAR가 흔들리고, 위를 보는 V자 골은 실루엣으로 깎이지 않기 때문입니다.",
        "mesh": {
            "p": "이 녹화에서는 판 경로가 모양 차이를 흡수하느라 카메라 자세를 크게 휘어 놓아, 그 자세로 만든 메시가 더 나쁩니다. "
                 "위 덮개가 깎이고 굴곡 p90이 {relief} mm입니다. 하자 {n}곳.",
            "a": "SAM 2 마스크로 깎은 껍질에서 LiDAR가 꿰뚫어 본 곳을 비워 메시를 만들고, ARKit 카메라 자세 그대로 검사 단계를 돌렸습니다. "
                 "높이가 {h} mm로 나오고 위 덮개에 빈 곳이 있어 아직 믿을 수 없습니다. 하자 후보 {n}곳이 촬영자 반사와 경첩 쪽에 몰립니다.",
        },
    },
}
POSE_KO = {"p": "판 경로 자세", "a": "ARKit 자세"}
POSE_TITLE = {"p": "판 경로가 고친 카메라 자세", "a": "ARKit 카메라 자세 그대로"}


def build_ds(data: Path, cfg: dict, timing: dict) -> dict:
    """An ex2 recording: the plate path's inspection surface and realistic view, and the mesh prototype
    with both pose sources (one panel, switched)."""
    plate = Path(cfg["plate"])
    face, txt = cfg["face"], DS_TEXT[cfg["id"]]
    dd = data / cfg["id"]
    dd.mkdir(exist_ok=True)
    files = copy_surface(plate, dd)
    d = json.loads((plate / "bundle" / "defects.json").read_text())
    dev, defects = d["device"], d.get("defects", [])
    c7 = add_c7(plate, dd, "c7", (plate / "bundle" / "texture.jpg").read_bytes())
    shape = {r["run"]: r for r in json.loads(Path(cfg["shape"]).read_text())}
    sp = shape[plate.name.replace("_fast_", "_base_")]           # the inspection is bit-identical: same numbers
    t = timing[cfg["timing"]]
    pin = pins(plate)
    variants, mesh_info = [], {}
    for key in ("p", "a"):
        mrun = Path(cfg["mesh"][key])
        T = frame_change(plate, mrun, face)
        mfiles = copy_surface(mrun, dd, f"mesh_{key}", T)
        md = json.loads((mrun / "bundle" / "defects.json").read_text())
        sm = shape[mrun.name]
        mesh_info[key] = {"dev": md["device"], "defects": md.get("defects", []), "shape": sm}
        n = len(md.get("defects", []))
        variants.append({"kind": "surface", "tone": "mesh", "chip": "메시 시제품", "variant": POSE_KO[key],
                         "title": f"메시 시제품, {POSE_TITLE[key]}",
                         "text": f"메시 {dims(md['device'])}. " + txt["mesh"][key].format(n=n, relief=r1(sm["relief_abs_mm_p90"][0]),
                                                                                       h=r1(md["device"]["thickness_mm"])),
                         "files": mfiles, "pins": pins(mrun, T)})
        rot = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
        print(cfg["id"], key, "mesh -> plate frame: rotation", round(float(rot), 2), "deg, shift mm", np.round(T[:3, 3], 2).tolist(), flush=True)
    order = ["p", "a"]
    panels = [
        {"kind": "surface", "tone": "old", "chip": "판 경로: 검사용 표면", "title": "판 경로 (지금 서비스), 검사용 표면",
         "text": f"서비스는 이 물건을 {dims(dev)} 판으로 맞췄고, 실패 코드 없이 끝났습니다. "
                 + txt["plate"].format(n=len(defects), iou=r1(sp["mask_iou_p50_p10"][1], 2)),
         "files": files, "pins": pin},
        {"kind": "c7", "tone": "final", "chip": "판 경로: 실물처럼 보기", "title": "판 경로, 실물처럼 보기",
         "text": "서비스가 이 녹화에 보여 줄 실물처럼 보기(C7)입니다. 찍은 방향에서는 그럴듯하지만, 옆에서 보면 경첩과 V자가 없는 납작한 판입니다.",
         "faces": [{"face": f["face"], "c7": f["c7"]} for f in c7], "files": {"model": files["model"], "overlay": files["overlay"]}, "pins": pin},
        {"variants": variants, "pick": order.index(cfg["pick"])},
    ]
    mp, ma = mesh_info["p"], mesh_info["a"]
    sh = lambda k, f: f(mesh_info[k]["shape"])          # noqa: E731
    facts = [
        ["녹화", txt["rec"]],
        ["놓인 상태", txt["place"]],
        ["판 경로 크기", f"{dims(dev)} (판)"],
        ["메시 크기", f"{dims(mp['dev'])} ({POSE_KO['p']}), {dims(ma['dev'])} ({POSE_KO['a']})"],
        ["찾은 하자", f"판 경로 {len(defects)}곳, 메시 {len(mp['defects'])}곳 ({POSE_KO['p']}) / {len(ma['defects'])}곳 ({POSE_KO['a']})"],
        ["처리 시간", f"판 경로 {r1(t['base']['total_s'] / 60)}분 → {r1(t['new']['total_s'] / 60)}분 (개선 전 → 뒤), "
                     f"메시 시제품은 검사만 약 {r1(mp['shape']['inspection_s'] / 60, 0)}분"],
    ]
    items = [
        ["LiDAR 대비 굴곡 p90", f"판 {r1(sp['relief_abs_mm_p90'][0])} mm → 메시 {sh('p', lambda s: r1(s['relief_abs_mm_p90'][0]))} mm ({POSE_KO['p']}) / "
                              f"{sh('a', lambda s: r1(s['relief_abs_mm_p90'][0]))} mm ({POSE_KO['a']}). 판 물체인 아이패드는 2.1 mm"],
        ["예상 번짐 p90", f"판 {r1(sp['smear_p90_mm_p50_90'][1])} mm → 메시 {sh('p', lambda s: r1(s['smear_p90_mm_p50_90'][1]))} / "
                         f"{sh('a', lambda s: r1(s['smear_p90_mm_p50_90'][1]))} mm"],
        ["마스크 IoU p10", f"판 {r1(sp['mask_iou_p50_p10'][1], 2)} → 메시 {sh('p', lambda s: r1(s['mask_iou_p50_p10'][1], 2))} / "
                          f"{sh('a', lambda s: r1(s['mask_iou_p50_p10'][1], 2))} (아이패드 0.97)"],
        ["텍스처 선명도", f"판 {r1(sp['texture_sharpness'], 2)} → 메시 {sh('p', lambda s: r1(s['texture_sharpness'], 2))} / "
                         f"{sh('a', lambda s: r1(s['texture_sharpness'], 2))} (회색 단계/mm, 클수록 또렷함)"],
    ] + [[f"실물처럼 보기 {FACE_KO[f['face']]} (판 경로)", c7_line(f)] for f in c7]
    return {
        "id": cfg["id"], "group": NEW_GROUP, "title": txt["title"], "kind": "실제 촬영 (11-26), 판이 아닌 물건",
        "device": "펼친 닌텐도 DS Lite (실제)", "place": txt["place"], "look": txt["look"],
        "size_mm": [round(dev["length_mm"], 1), round(dev["width_mm"], 1), round(dev["thickness_mm"], 1)],
        "faces": [{"face": face}], "defects": len(defects), "panels": panels, "facts": facts, "items": items,
    }


def main(out: Path) -> None:
    shutil.rmtree(out / "data", ignore_errors=True)        # no files left over from an earlier build
    shutil.copytree(SITE, out, dirs_exist_ok=True)
    copy_modules(out)
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    timing = {r["name"]: r for r in json.loads(TIMING.read_text())}
    index = []
    for cfg in T1126:
        index.append(build_ex3(data, cfg, timing) if cfg["id"] == "ex3" else build_ds(data, cfg, timing))
    for ex in EXAMPLES:
        index.append(build_old(data, ex))
    fig = data / "fig"
    fig.mkdir(exist_ok=True)
    for name in FIGURES:
        shutil.copy2(Path("runs/t1126/report") / name, fig / name)
    (data / "examples.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
