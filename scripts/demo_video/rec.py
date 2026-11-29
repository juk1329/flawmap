"""Recording takes of the running demo service for the demo video.

A take drives the pages in headless Chromium the way a person would and keeps every frame the
compositor paints, with its time (CDP screencast, about 60 fps while something moves), plus a log of
what happened when: where the pointer went, presses, captions and named marks. Chromium draws WebGL on
the GPU (ANGLE over Vulkan), so the 3D views turn as smoothly as in a desktop browser. ``compose.py``
edits the takes into the video and draws the pointer, the captions and the speed-ups.

    from rec import Take
    async with Take("upload") as t:
        await t.goto("/")
        await t.start()
        t.caption("첫 화면", chapter=1)
        await t.click("a.btn.big")

Output: runs/demo_video/takes/<name>/frames/000123.jpg and take.json (frame times, events, console
errors). Only the page is recorded, never an address bar; an input showing a result link has the
link's token masked (see MASK), so a recorded owner or share token cannot leak through the video.
Run with the base Python that has Playwright (``~/anaconda3/bin/python``).
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import shutil
import time
from pathlib import Path

from playwright.async_api import async_playwright

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "runs" / "demo_video"
BASE = "http://127.0.0.1:8000"
VIEW = (1920, 960)         # the page; compose.py adds a 120 px caption band below it (1920 x 1080)
# WebGL on the GPU in headless Chromium (default is SwiftShader on the CPU)
ARGS = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--hide-scrollbars"]
# any input whose value is a result link shows the token as dots (the owner page's share box)
MASK = r"""
(() => {
  const d = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value');
  Object.defineProperty(HTMLInputElement.prototype, 'value', {
    configurable: true,
    get() { return d.get.call(this); },
    set(v) { d.set.call(this, typeof v === 'string'
      ? v.replace(/(https?:\/\/[^\/\s]+)?\/(r|s)\/[A-Za-z0-9_\-]{6,}/g, (m, host, kind) => `${host ? '…' : ''}/${kind}/••••••••`) : v); },
  });
})();
"""


def _ease(s: float) -> float:
    return s * s * (3 - 2 * s)


class Take:
    def __init__(self, name: str, view: tuple[int, int] = VIEW, quality: int = 92):
        self.name, self.view, self.quality = name, view, quality
        self.dir = ROOT / "takes" / name
        self.frames: list[float] = []
        self.events: list[dict] = []
        self.errors: list[str] = []
        self.pos = (view[0] * 0.62, view[1] * 0.55)
        self._acks: set = set()
        self._recording = False

    # ------------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> "Take":
        if self.dir.exists():
            shutil.rmtree(self.dir)
        (self.dir / "frames").mkdir(parents=True)
        self._pw = await async_playwright().start()
        self.browser = await self._pw.chromium.launch(headless=True, args=ARGS)
        self.ctx = await self.browser.new_context(viewport={"width": self.view[0], "height": self.view[1]}, device_scale_factor=1,
                                                  locale="ko-KR", timezone_id="Asia/Seoul", color_scheme="light")
        await self.ctx.add_init_script(MASK)
        self.page = await self.ctx.new_page()
        self.page.on("console", lambda m: self.errors.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
        self.page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))
        self.cdp = await self.ctx.new_cdp_session(self.page)
        self.cdp.on("Page.screencastFrame", self._frame)
        return self

    async def start(self) -> None:
        """Start keeping frames (after the first page has loaded, so the video never opens on a blank page)."""
        await self.page.mouse.move(*self.pos)
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": self.quality, "everyNthFrame": 1})
        self._recording = True
        self.log("start")
        self.log("pos", x=self.pos[0], y=self.pos[1])

    async def __aexit__(self, *exc) -> None:
        self.log("end")
        if self._recording:
            try:
                await self.cdp.send("Page.stopScreencast")
            except Exception:
                pass
        await asyncio.sleep(0.3)
        for a in list(self._acks):
            a.cancel()
        (self.dir / "take.json").write_text(json.dumps({"name": self.name, "view": self.view, "frames": self.frames,
                                                        "events": self.events, "errors": self.errors}, ensure_ascii=False))
        await self.browser.close()
        await self._pw.stop()

    def _frame(self, params: dict) -> None:
        k = len(self.frames)
        (self.dir / "frames" / f"{k:06d}.jpg").write_bytes(base64.b64decode(params["data"]))
        self.frames.append(float(params["metadata"]["timestamp"]))
        task = asyncio.ensure_future(self._ack(params["sessionId"]))
        self._acks.add(task)
        task.add_done_callback(self._acks.discard)

    async def _ack(self, sid) -> None:
        try:
            await self.cdp.send("Page.screencastFrameAck", {"sessionId": sid})
        except Exception:
            pass

    # ------------------------------------------------------------------ log
    def log(self, kind: str, **kw) -> None:
        self.events.append({"t": time.time(), "kind": kind, **kw})

    def caption(self, text: str | None, chapter: int | None = None, title: str | None = None) -> None:
        """The caption from now on (None clears it); ``chapter``/``title`` name the step of the service."""
        self.log("caption", text=text, chapter=chapter, title=title)

    def mark(self, name: str) -> None:
        self.log("mark", name=name)

    async def hold(self, s: float) -> None:
        await asyncio.sleep(s)

    async def note(self, name: str, target, nth: int = 0) -> None:
        """Logs where an element is now (a named box the edit can zoom to)."""
        b = await self.box(target, nth)
        self.log("box", name=name, x=b["x"], y=b["y"], w=b["width"], h=b["height"])

    # ------------------------------------------------------------------ pages
    async def goto(self, path: str, wait: str = "networkidle") -> None:
        await self.page.goto(path if path.startswith("http") else BASE + path, wait_until=wait)
        self.log("goto", path=path.split("?")[0][:3] + "…" if path.startswith(("/s/", "/r/")) else path)

    async def until(self, js: str, timeout: float = 60.0, arg=None) -> None:
        await self.page.wait_for_function(js, arg=arg, timeout=timeout * 1000, polling=100)

    async def scroll(self, target: str | None, top: float, dur: float = 0.8) -> None:
        """Scrolls the element (or the window when ``target`` is None) to ``top`` px, eased."""
        await self.page.evaluate(
            """([sel, top, ms]) => new Promise((res) => {
                 const el = sel ? document.querySelector(sel) : document.scrollingElement;
                 const y0 = el.scrollTop, t0 = performance.now();
                 const step = (now) => { const s = Math.min(1, (now - t0) / ms); const e = s * s * (3 - 2 * s);
                   el.scrollTop = y0 + (top - y0) * e; if (s < 1) requestAnimationFrame(step); else res(); };
                 requestAnimationFrame(step); })""", [target, top, dur * 1000])
        self.log("scroll", target=target, top=top)

    # ------------------------------------------------------------------ pointer and keys
    async def box(self, target, nth: int = 0) -> dict:
        loc = self.page.locator(target) if isinstance(target, str) else target
        b = await loc.nth(nth).bounding_box()
        if b is None:
            raise RuntimeError(f"not visible: {target}")
        return b

    async def point(self, target, fx: float = 0.5, fy: float = 0.5, nth: int = 0) -> tuple[float, float]:
        b = await self.box(target, nth)
        return b["x"] + b["width"] * fx, b["y"] + b["height"] * fy

    async def move(self, x: float, y: float, dur: float = 0.6) -> None:
        """Glides the pointer to (x, y) along a slight arc, eased in and out."""
        x0, y0 = self.pos
        dist = math.hypot(x - x0, y - y0)
        n = max(2, int(dur * 60))
        bend = min(40.0, 0.08 * dist)
        nx, ny = ((y0 - y) / dist, (x - x0) / dist) if dist > 1 else (0.0, 0.0)
        for i in range(1, n + 1):
            s = i / n
            e = _ease(s)
            arc = math.sin(math.pi * e) * bend
            px, py = x0 + (x - x0) * e + nx * arc, y0 + (y - y0) * e + ny * arc
            await self.page.mouse.move(px, py)
            self.pos = (px, py)
            self.log("pos", x=px, y=py)
            await asyncio.sleep(1 / 60)

    async def move_to(self, target, fx: float = 0.5, fy: float = 0.5, dur: float = 0.6, nth: int = 0) -> None:
        await self.move(*(await self.point(target, fx, fy, nth)), dur=dur)

    async def press(self, hold: float = 0.09, button: str = "left") -> None:
        self.log("down", button=button)
        await self.page.mouse.down(button=button)
        await asyncio.sleep(hold)
        await self.page.mouse.up(button=button)
        self.log("up", button=button)

    async def click(self, target=None, fx: float = 0.5, fy: float = 0.5, dur: float = 0.6, nth: int = 0, settle: float = 0.15) -> None:
        if target is not None:
            await self.move_to(target, fx, fy, dur, nth)
        await asyncio.sleep(settle)
        await self.press()

    async def dblclick(self, target=None, fx: float = 0.5, fy: float = 0.5, dur: float = 0.6) -> None:
        if target is not None:
            await self.move_to(target, fx, fy, dur)
        await asyncio.sleep(0.15)
        x, y = self.pos
        self.log("down", button="left")
        await self.page.mouse.dblclick(x, y)
        self.log("up", button="left")

    async def drag(self, dx: float, dy: float, dur: float = 1.2, button: str = "left", ease: bool = True) -> None:
        """Presses at the pointer, moves by (dx, dy) and lets go: turns or pans the 3D views."""
        x0, y0 = self.pos
        self.log("down", button=button, drag=True)
        await self.page.mouse.down(button=button)
        n = max(2, int(dur * 60))
        for i in range(1, n + 1):
            s = i / n
            e = _ease(s) if ease else s
            px, py = x0 + dx * e, y0 + dy * e
            await self.page.mouse.move(px, py)
            self.pos = (px, py)
            self.log("pos", x=px, y=py)
            await asyncio.sleep(1 / 60)
        await self.page.mouse.up(button=button)
        self.log("up", button=button)

    async def wheel(self, dy: float, dur: float = 0.8) -> None:
        n = max(1, int(dur * 30))
        for _ in range(n):
            await self.page.mouse.wheel(0, dy / n)
            self.log("wheel", dy=dy / n)
            await asyncio.sleep(1 / 30)

    async def type(self, text: str, delay: float = 0.085) -> None:
        for ch in text:
            await self.page.keyboard.type(ch)
            await asyncio.sleep(delay)
        self.log("type", n=len(text))

    async def key(self, name: str) -> None:
        await self.page.keyboard.press(name)
        self.log("key", name=name)

    async def choose_file(self, target, path: Path, dur: float = 0.6) -> None:
        """Clicks a file field (or its label) and picks ``path`` in the file chooser that opens."""
        await self.move_to(target, dur=dur)
        await asyncio.sleep(0.15)
        async with self.page.expect_file_chooser() as fc:
            await self.press()
        await (await fc.value).set_files(str(path))
        self.log("file", name=Path(path).name)


def save_private(take: Take, name: str, value: str) -> None:
    """A token-bearing URL another take needs, kept beside the take with owner-only permissions; never printed."""
    p = take.dir / name
    p.write_text(value)
    p.chmod(0o600)


def read_private(take_name: str, name: str) -> str:
    return (ROOT / "takes" / take_name / name).read_text().strip()
