"""Take "result": the requester's own result of a request take ("public" or "upload"): the 3D view,
defects with their close-ups, real frames and the original video, the real-video view, and sharing
by link. It starts on the finished inspection page where the request take ends. What it shows comes
from the result: the faces filmed (an unfilmed face is shown hatched), the clearest crack, another
defect from the list.

    ~/anaconda3/bin/python scripts/demo_video/take_result.py [--name result] [--source public]

Sharing is turned on while recording to show the share box (its address masked) and turned off
again afterwards; the inspection is never put on the public list.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import urllib.request

from rec import BASE, Take, read_private
from viewer_moves import defects, filmed_faces, pin, spin_outline_point, turn, wait_viewer

RANK = {"high": 2, "medium": 1, "low": 0}


def set_share(owner_url: str, body: dict) -> dict:
    owner = owner_url.rstrip("/").split("/")[-1]
    req = urllib.request.Request(f"{BASE}/api/inspections/{owner}/share", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        d = json.loads(r.read())
    return {k: d.get(k) for k in ("published", "listed", "share_env")}


def pick(ds: list[dict]) -> tuple[dict, dict | None]:
    """The defect to open first (a crack on the back if any, else the surest and longest crack) and a
    second, different one for the list (a medium scratch, a frame defect, or the next one)."""
    cracks = [d for d in ds if d["type"] == "crack"]
    first = next((d for d in cracks if d["chart"] == "back"), None) or \
        max(cracks or ds, key=lambda d: (RANK.get(d["confidence"], 0), d["length"]))
    rest = [d for d in ds if d["id"] != first["id"]]
    second = next((d for d in rest if d["type"] == "scratch" and d["confidence"] == "medium"), None) or \
        next((d for d in rest if d["chart"] == "frame"), None) or (rest[0] if rest else None)
    return first, second


async def main(name: str, source: str) -> None:
    owner_url = read_private(source, "owner_url")
    try:
        async with Take(name) as t:
            p = t.page
            await t.goto(owner_url)
            await t.until("() => !document.getElementById('doneSec').hidden")
            t.pos = await t.point("#viewLink")          # where the request take left the pointer
            await t.hold(1.0)
            await t.start()
            t.mark("owner")
            t.caption("처리가 끝나면 찾은 하자와 촬영된 면의 비율, 더 찍으면 좋은 곳을 보여 줍니다.", 4, "검수 결과")
            await t.hold(0.8)
            await t.click("#viewLink", dur=0.3)
            await p.wait_for_url("**/view")
            await wait_viewer(t)
            t.mark("viewer")
            t.caption("찍은 영상으로 만든 3D 결과입니다. 끌어서 돌리고 휠로 확대합니다. 실물처럼 보기는 영상의 반사와 실제 프레임으로 그립니다.", 5, "3D 결과")
            await t.hold(1.5)
            await turn(t, 360, -40, dur=2.6, at=(0.36, 0.6))
            await t.hold(0.8)
            await t.wheel(-380, dur=0.9)
            await t.hold(0.9)
            await t.wheel(380, dur=0.8)
            await t.hold(0.5)
            faces = await filmed_faces(t)
            if "back" in faces:
                await t.click("#viewBack", dur=1.0)
                await t.hold(1.6)
                await turn(t, -130, -24, dur=2.2, at=(0.6, 0.55))
                await t.hold(0.8)
            else:
                t.caption("찍지 않은 면은 빗금으로 '확인하지 못한 곳'이라고 표시합니다. 이 영상은 화면 쪽만 찍었습니다.", 5, "3D 결과")
                await t.click("#viewBack", dur=0.9)
                await t.hold(2.4)
                await t.click("#viewFront", dur=0.8)
                await t.hold(1.0)

            t.mark("defects")
            ds = await defects(t)
            first, second = pick(ds)
            t.caption("빨간 번호가 찾은 하자입니다. 누르면 그 자리로 다가가고, 확대 사진과 실제 장면이 옆에 나옵니다.", 6, "하자 확인")
            await t.click(pin(t, first["id"]), dur=1.0)
            await t.hold(1.0)
            t.mark("loupe")
            await t.note("loupe", "#loupe")
            await t.hold(1.2)
            if first["zoom"]:
                t.caption("왼쪽은 가장 선명한 장면을 표면에 펴서 0.05 mm 간격으로 다시 그린 확대 사진, 오른쪽은 실제 장면입니다.", 6, "하자 확인")
            else:
                t.caption("왼쪽 원은 이 하자가 가장 잘 보인 장면이고, 오른쪽에서 이 하자가 찍힌 다른 장면들을 넘겨 봅니다.", 6, "하자 확인")
            await t.click("#loupeNext", dur=0.9)
            await t.hold(1.6)
            t.caption("오른쪽에는 위치, 크기, 확실한 정도와 근거 장면이 정리됩니다. 장면에서 바로 원본 영상을 틀 수 있습니다.", 6, "하자 확인")
            await t.move_to("#detail", 0.4, 0.3, dur=0.9)
            await t.scroll(".panel", await p.evaluate("() => document.getElementById('detail').offsetTop - 16"), dur=1.2)
            await t.hold(1.0)
            ev = await p.evaluate("() => { const b = document.querySelector('#dEvidence .play'); const r = b.getBoundingClientRect(); return [r.bottom, innerHeight]; }")
            if ev[0] > ev[1] - 8:
                await t.scroll(".panel", await p.evaluate("() => document.querySelector('.panel').scrollTop") + ev[0] - ev[1] + 60, dur=0.8)
            t.mark("evidence")
            await t.note("detail", "#detail")
            await t.click("#dEvidence .play", dur=1.0)
            await t.hold(0.6)
            t.mark("player")
            await t.note("player", "#player")
            await t.hold(3.0)
            await t.click("#playerClose", dur=0.7)
            await t.hold(0.5)

            if second:
                t.caption("목록에서 다른 하자를 고르거나 이전·다음 하자로 차례로 넘겨 봅니다.", 6, "하자 확인")
                await t.scroll(".panel", await p.evaluate("() => document.getElementById('defectList').offsetTop - 60"), dur=0.9)
                await t.click(f"#defectList button[data-id='{second['id']}']", dur=1.0)
                await t.hold(1.0)
                t.mark("loupe2")
                await t.note("loupe2", "#loupe")
                await t.hold(1.6)
            await t.click("#loupeClose", dur=0.9)
            await t.hold(0.3)
            await t.click("#homeView", dur=0.8)
            await t.hold(1.0)

            t.mark("spin")
            t.caption("실제 영상으로 보기: 실제로 찍힌 장면을 돌려 보며 같은 하자를 빨간 윤곽으로 확인합니다.", 7, "실제 영상으로 확인")
            await t.click(".modes button[data-mode='spin']", dur=1.0)
            await t.hold(1.5)
            sx, sy = await t.point(".spinframe", 0.55, 0.5)
            await t.move(sx, sy, dur=0.7)
            await t.drag(-420, 0, dur=3.0, ease=False)
            await t.hold(0.6)
            o = await spin_outline_point(t)
            if o:
                t.caption("윤곽을 누르면 그 하자가 골라지고 오른쪽에 설명이 나옵니다.", 7, "실제 영상으로 확인")
                await t.move(o["x"], o["y"], dur=0.9)
                await t.hold(0.3)
                await t.press()
                await t.hold(2.2)
            other_pass = p.locator("#spinPasses button[aria-pressed='false']")
            if await other_pass.count():
                t.caption("다른 면을 찍은 영상으로 바꿔 볼 수 있습니다.", 7, "실제 영상으로 확인")
                await t.click(other_pass, dur=1.0)
                await t.hold(1.0)
                await t.move(sx, sy, dur=0.8)
                await t.drag(320, 0, dur=2.4, ease=False)
                await t.hold(0.8)
            t.caption("3D로 돌아가면 마지막으로 본 장면을 찍은 방향에서 모델을 봅니다.", 7, "실제 영상으로 확인")
            await t.click(".modes button[data-mode='model']", dur=1.0)
            await t.hold(2.4)

            t.mark("share")
            t.caption("결과는 요청한 사람이 확인한 뒤 나눌지 정합니다.", 8, "결과 나누기")
            await t.scroll(".panel", 0, dur=0.9)            # the way back is at the top of the panel
            await t.hold(0.3)
            await t.click(".svc-back a", dur=1.1)
            await p.wait_for_url("**/s/*")
            await t.until("() => !document.getElementById('publishSec').hidden")
            await t.hold(0.5)
            top = await p.evaluate("() => document.getElementById('publishSec').getBoundingClientRect().top + scrollY - 120")
            await t.scroll(None, top, dur=1.2)
            await t.hold(0.4)
            t.caption("링크로 공유하면 받은 사람은 같은 3D 결과와 근거 장면을 읽기 전용으로 봅니다. 공유는 언제든 멈출 수 있습니다.", 8, "결과 나누기")
            await t.click("#publish", dur=0.9)
            await t.until("() => !document.getElementById('shareBox').hidden", 10)
            await t.hold(1.4)
            await t.move_to("#copy", dur=0.8)
            await t.hold(1.0)
            await t.move_to("#listed", dur=0.8)
            await t.hold(1.6)
            t.mark("end")
    finally:
        print("sharing after the take:", set_share(owner_url, {"published": False, "listed": False}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="result")
    ap.add_argument("--source", default="public", help="the request take whose result this is")
    a = ap.parse_args()
    asyncio.run(main(a.name, a.source))
