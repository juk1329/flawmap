"""The demo video's own graphics, drawn as HTML in the service's type and colours (IBM Plex Sans KR,
paper, ink and the grey mat; red stays for defects) and kept as PNGs: the caption band under the page
and the title, section and closing cards. Each picture is cached under runs/demo_video/overlays by
the hash of what it shows.

    render([{"kind": "band", "chapter": 2, "title": "검수 요청", "text": "...", "badge": None}, {"kind": "card", ...}])
"""
from __future__ import annotations

import asyncio
import hashlib
import html
import json
from pathlib import Path

from playwright.async_api import async_playwright

from rec import ROOT

OUT = ROOT / "overlays"
FONT = '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600&display=swap" rel="stylesheet">'
CSS = """
:root { --mat-top:#d9dbdf; --mat-bottom:#c4c8ce; --paper:#f5f6f7; --ink:#1d2125; --ink-2:#5b6168; --dim:#a7adb4; --rule:rgba(245,246,247,.2); }
* { box-sizing:border-box; }
html, body { margin:0; }
body { font-family:"IBM Plex Sans KR", sans-serif; word-break:keep-all; font-variant-numeric:tabular-nums; }
.band { width:1920px; height:120px; background:var(--ink); color:var(--paper); display:flex; align-items:center; padding:0 64px; gap:32px; }
.step { flex:0 0 268px; display:flex; align-items:center; gap:16px; height:60px; border-right:1px solid var(--rule); }
.num { flex:0 0 40px; height:40px; border:1.5px solid var(--paper); border-radius:6px; display:grid; place-items:center; font-weight:600; font-size:20px; }
.title { font-size:21px; font-weight:600; line-height:1.3; }
.text { flex:1; font-size:28px; font-weight:500; line-height:1.38; }
.text.long { font-size:24px; }
.badge { flex:0 0 auto; font-size:19px; font-weight:500; border:1px solid rgba(245,246,247,.45); border-radius:999px; padding:9px 18px; color:var(--paper); }
.card { width:1920px; height:1080px; background:radial-gradient(120% 95% at 70% 30%, var(--mat-top), var(--mat-bottom)); color:var(--ink);
  padding:0 0 0 220px; display:flex; flex-direction:column; justify-content:center; }
.brand { display:flex; align-items:center; gap:12px; font-size:26px; font-weight:600; margin-bottom:56px; }
.mark { width:22px; height:22px; border:1.5px solid var(--ink); background:conic-gradient(var(--ink) 0 25%, #fff 0 50%, var(--ink) 0 75%, #fff 0); }
.card h1 { font-size:76px; line-height:1.18; font-weight:600; margin:0 0 26px; letter-spacing:-0.015em; max-width:1300px; }
.card .sub { font-size:32px; line-height:1.5; color:var(--ink-2); margin:0 0 64px; max-width:1240px; }
.parts { list-style:none; margin:0; padding:0; display:grid; gap:18px; font-size:28px; }
.parts li { display:flex; gap:22px; align-items:baseline; }
.parts b { flex:0 0 150px; font-weight:600; }
.foot { position:absolute; left:220px; bottom:70px; font-size:21px; color:var(--ink-2); }
.kicker { font-size:28px; font-weight:600; color:var(--ink-2); margin-bottom:22px; }
"""


def _key(spec: dict) -> str:
    return hashlib.sha1(json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def path_of(spec: dict) -> Path:
    return OUT / f"{spec['kind']}_{_key(spec)}.png"


def _band(s: dict) -> str:
    e = html.escape
    step = ""
    if s.get("title"):
        num = f'<span class="num">{s["chapter"]}</span>' if s.get("chapter") else ""
        step = f'<div class="step">{num}<span class="title">{e(s["title"])}</span></div>'
    text = s.get("text") or ""
    cls = "text long" if len(text) > 58 else "text"
    badge = f'<span class="badge">{e(s["badge"])}</span>' if s.get("badge") else ""
    return f'<div class="band">{step}<div class="{cls}">{e(text)}</div>{badge}</div>'


def _card(s: dict) -> str:
    e = html.escape
    parts = "".join(f"<li><b>{e(a)}</b><span>{e(b)}</span></li>" for a, b in s.get("parts", []))
    kicker = f'<div class="kicker">{e(s["kicker"])}</div>' if s.get("kicker") else ""
    foot = f'<div class="foot">{e(s["foot"])}</div>' if s.get("foot") else ""
    return (f'<div class="card"><div class="brand"><span class="mark"></span>flawmap</div>{kicker}<h1>{e(s["title"])}</h1>'
            f'<p class="sub">{e(s.get("sub", ""))}</p>' + (f'<ul class="parts">{parts}</ul>' if parts else "") + f"{foot}</div>")


async def _render(specs: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [s for s in specs if not path_of(s).exists()]
    if not todo:
        return
    async with async_playwright() as p:
        b = await p.chromium.launch(headless=True)
        pg = await b.new_page(viewport={"width": 1920, "height": 1080})
        for s in todo:
            body = _band(s) if s["kind"] == "band" else _card(s)
            await pg.set_content(f'<!doctype html><html lang="ko"><head><meta charset="utf-8">{FONT}<style>{CSS}</style></head>'
                                 f"<body>{body}</body></html>", wait_until="networkidle")
            await pg.evaluate("() => document.fonts.ready")
            el = await pg.query_selector(".band, .card")
            await el.screenshot(path=str(path_of(s)))
        await b.close()


def render(specs: list[dict]) -> dict[str, Path]:
    """PNG for every spec (``kind``: band | card), drawing only the ones not cached yet."""
    uniq = {_key(s): s for s in specs}
    asyncio.run(_render(list(uniq.values())))
    return {k: path_of(s) for k, s in uniq.items()}
