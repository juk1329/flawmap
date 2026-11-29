"""Moves on the result page shared by the takes: turning the model, picking defects and stepping
through the real-video view. Positions come from the page (pins, panel, the spin frame's outlines),
so the same moves work on any result."""
from __future__ import annotations

import re

from rec import Take


async def wait_viewer(t: Take, realistic: bool = True) -> None:
    await t.until("() => document.getElementById('status3d') && document.getElementById('status3d').textContent === ''", 90)
    if realistic:
        await t.until("() => document.getElementById('showReal').checked || document.getElementById('showReal').disabled", 120)
    await t.hold(1.0)


async def defects(t: Take) -> list[dict]:
    return await t.page.evaluate("""async () => {
        const base = (window.FLAWMAP && window.FLAWMAP.bundle) || '';
        const d = await (await fetch(base + 'defects.json')).json();
        return d.defects.map((x) => ({ id: x.id, type: x.type, chart: x.chart, part: x.part, confidence: x.confidence, label: x.label_ko,
                                       length: x.size.length_mm, zoom: Boolean(x.zoom) }));
    }""")


async def filmed_faces(t: Take) -> list[str]:
    """The faces the result's recordings were taken of (screen, back)."""
    return await t.page.evaluate("""async () => {
        const base = (window.FLAWMAP && window.FLAWMAP.bundle) || '';
        const d = await (await fetch(base + 'defects.json')).json();
        return d.capture.passes.map((p) => p.face_up);
    }""")


def pin(t: Take, did: int):
    return t.page.locator("#pins .pin").filter(has_text=re.compile(rf"^{did}$"))


async def canvas_point(t: Take, fx: float, fy: float) -> tuple[float, float]:
    return await t.point("#c3d", fx, fy)


async def turn(t: Take, dx: float, dy: float = 0.0, dur: float = 2.0, at=(0.5, 0.55)) -> None:
    """Turns the model by dragging on an empty-ish part of the canvas."""
    x, y = await canvas_point(t, *at)
    await t.move(x, y, dur=0.7)
    await t.drag(dx, dy, dur=dur)


async def spin_outline_point(t: Take, did: int | None = None):
    """Screen point inside a red outline of the real frame now shown (defect ``did`` or any)."""
    return await t.page.evaluate("""async (did) => {
        const base = (window.FLAWMAP && window.FLAWMAP.bundle) || '';
        const d = await (await fetch(base + 'defects.json')).json();
        const img = document.getElementById('spinimg');
        const src = img.getAttribute('src') || '';
        for (const p of d.spin.passes) for (const b of p.bands) for (const f of b.frames) {
            if (!src.endsWith(f.img)) continue;
            const o = f.outlines.find((x) => did == null || x.id === did);
            if (!o) return null;
            const pts = o.polys[0];
            let cx = 0, cy = 0;
            for (const [x, y] of pts) { cx += x; cy += y; }
            cx /= pts.length; cy /= pts.length;
            const r = img.getBoundingClientRect();
            return { x: r.left + cx * r.width / img.naturalWidth, y: r.top + cy * r.height / img.naturalHeight, id: o.id };
        }
        return null;
    }""", did)


async def spin_has_outline(t: Take) -> bool:
    return bool(await spin_outline_point(t))
