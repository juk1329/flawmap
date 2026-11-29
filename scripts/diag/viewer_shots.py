"""Screenshots of a run's 3D result in the viewer of the running demo service (local /?run=<name>),
from a few turns, with the realistic view on (when the run has one) and off.

    ~/anaconda3/bin/python scripts/diag/viewer_shots.py <run name under runs/> <out prefix> [--size 1280x800]

Writes <out prefix>_real_0.png ... (realistic view) and <out prefix>_surface_0.png ... (inspection
texture). Headless Chromium with WebGL on the GPU (ANGLE over Vulkan), as for the demo videos.
No server is started: the demo service on 127.0.0.1:8000 serves the run locally.
"""
from __future__ import annotations

import argparse
import asyncio

from playwright.async_api import async_playwright

BASE = "http://127.0.0.1:8000"
ARGS = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--hide-scrollbars"]
TURNS = [(0, 0), (0.11, 0.0), (0.11, 0.0), (0.0, -0.08), (0.11, 0.0)]     # canvas fractions dragged before each shot (a canvas height is a full turn)


async def shoot(run: str, prefix: str, w: int, h: int) -> None:
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=ARGS)
        pg = await b.new_page(viewport={"width": w, "height": h})
        await pg.goto(f"{BASE}/?run={run}")
        await pg.wait_for_function("() => document.getElementById('status3d') && document.getElementById('status3d').textContent === ''",
                                   timeout=120_000)
        # a result with the realistic view (bundle_version 2) shows its toggle once that layer has loaded
        v2 = await pg.evaluate("""async () => { const base = (window.FLAWMAP && window.FLAWMAP.bundle) || '';
            const d = await (await fetch(base + 'defects.json')).json(); return (d.bundle_version || 1) >= 2; }""")
        if v2:
            try:
                await pg.wait_for_function("() => { const t = document.getElementById('realToggle'); return t && !t.hidden; }", timeout=90_000)
            except Exception:
                pass
        has_real = await pg.evaluate("() => { const t = document.getElementById('realToggle'); return t && !t.hidden; }")
        modes = (["real"] if has_real else []) + ["surface"]
        for mode in modes:
            if has_real:
                want = mode == "real"
                await pg.evaluate(f"""() => {{ const c = document.getElementById('showReal');
                    if (c.checked !== {str(want).lower()}) c.click(); }}""")
            await pg.wait_for_timeout(2500)
            box = await pg.locator("#c3d").bounding_box()
            for k, (dx, dy) in enumerate(TURNS):
                if dx or dy:
                    x0, y0 = box["x"] + 0.5 * box["width"], box["y"] + 0.55 * box["height"]
                    await pg.mouse.move(x0, y0)
                    await pg.mouse.down()
                    for s in range(1, 21):
                        await pg.mouse.move(x0 + dx * box["width"] * s / 20, y0 + dy * box["height"] * s / 20)
                        await pg.wait_for_timeout(15)
                    await pg.mouse.up()
                    await pg.wait_for_timeout(1200)
                await pg.locator("#c3d").screenshot(path=f"{prefix}_{mode}_{k}.png")
            # back to the start for the next mode ("기기 전체 보기": the Home key on the page)
            await pg.evaluate("() => document.activeElement && document.activeElement.blur()")
            await pg.keyboard.press("Home")
            await pg.wait_for_timeout(1500)
        await b.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("prefix")
    ap.add_argument("--size", default="1280x800")
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.split("x"))
    asyncio.run(shoot(a.run, a.prefix, w, h))


if __name__ == "__main__":
    main()
