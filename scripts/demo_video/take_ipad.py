"""Take "ipad": the team's real iPad Pro 13" recording as anyone with the link sees it, opened from
the home page through the results list: the realistic view, a defect with its close-up and real
frames, the real-video view, and back to 3D from the frame's direction. Its own video, so its steps
are numbered on their own.

    ~/anaconda3/bin/python scripts/demo_video/take_ipad.py [--name ipad]
"""
from __future__ import annotations

import argparse
import asyncio

from rec import Take
from viewer_moves import defects, pin, spin_outline_point, turn, wait_viewer

LIST, REAL, DEFECT, SPIN = (1, "검수 결과 목록"), (2, "실물처럼 보기"), (3, "하자 확인"), (4, "실제 영상으로 확인")


async def main(name: str) -> None:
    async with Take(name) as t:
        p = t.page
        await t.goto("/")
        await t.until("() => !/불러오는 중/.test(document.getElementById('heroCap').textContent)", 90)
        await t.hold(3.0)
        await t.start()
        t.mark("home")
        t.caption("요청자가 공개한 검수 결과는 누구나 검수 결과 목록에서 열어 볼 수 있습니다.", *LIST)
        await t.hold(2.2)
        await t.click("a.btn.big >> text=검수 결과 보기", dur=1.0)
        await p.wait_for_url("**/gallery")
        await t.until("() => document.querySelectorAll('a.listing').length > 0")
        t.mark("gallery")
        t.caption("팀이 나무 바닥 위에서 실제로 찍은 아이패드 프로 13\"의 결과를 엽니다.", *LIST)
        await t.hold(1.0)
        row = p.locator("a.listing").filter(has_text="아이패드")
        await t.move_to(row, 0.3, 0.5, dur=1.0)
        await t.hold(1.0)
        await t.click(row, 0.62, 0.5, dur=0.7)
        await p.wait_for_url("**/r/*")
        await wait_viewer(t)
        t.mark("viewer")
        t.caption("화면과 뒷면을 한 번씩 찍은 실제 촬영본입니다. 보드와 도면 없이 촬영본에서 잰 판 모양으로 만들었습니다.", *REAL)
        await t.hold(2.0)
        await turn(t, 420, -20, dur=3.0, at=(0.38, 0.62))
        await t.hold(1.2)
        t.caption("왼쪽 아래 사진은 지금 보는 방향에서 실제로 찍힌 장면입니다. 모델을 돌리면 함께 바뀝니다.", *REAL)
        await t.move_to("#inset", 0.62, 0.42, dur=1.0)
        await t.hold(1.6)
        await turn(t, -150, 0, dur=2.2, at=(0.45, 0.6))
        await t.hold(1.0)
        await t.move_to("#inset", 0.62, 0.42, dur=0.8)
        await t.hold(1.4)
        await t.click("#viewBack", dur=1.0)
        await t.hold(2.0)
        t.mark("real")
        t.caption("실물처럼 보기는 영상에 찍힌 반사와 실제 프레임으로 그려, 알루미늄과 카메라가 찍힌 그대로 보입니다.", *REAL)
        await turn(t, -190, -36, dur=2.8, at=(0.6, 0.5))
        await t.hold(1.6)
        await turn(t, 150, 30, dur=2.4, at=(0.5, 0.5))
        await t.hold(1.2)
        await t.click("#showReal", dur=0.9)
        t.caption("끄면 하자를 판정하는 표면 텍스처가 보입니다. 하자를 고르면 자동으로 이 모습으로 바뀝니다.", *REAL)
        await t.hold(2.4)
        await t.click("#showReal", dur=0.4)
        await t.hold(1.6)
        t.mark("defect")
        ds = await defects(t)
        spot = next((d for d in ds if d["type"] == "spot"), ds[0])
        t.caption("하자 후보를 누르면 그 자리로 다가가고, 확대 사진과 그 하자가 찍힌 실제 장면이 옆에 나옵니다.", *DEFECT)
        await t.click(pin(t, spot["id"]), dur=1.0)
        await t.hold(1.0)
        t.mark("loupe")
        await t.note("loupe", "#loupe")
        await t.hold(1.6)
        await t.click("#loupeNext", dur=0.9)
        await t.hold(1.4)
        await t.click("#loupeNext", dur=0.4)
        await t.hold(1.6)
        t.caption("오른쪽에 위치와 크기, 몇 개의 장면에서 보였는지로 매긴 확실한 정도가 정리됩니다.", *DEFECT)
        await t.move_to("#detail", 0.4, 0.3, dur=1.0)
        await t.scroll(".panel", await p.evaluate("() => document.getElementById('detail').offsetTop - 16"), dur=1.4)
        t.mark("detail")
        await t.note("detail", "#detail")
        await t.hold(2.8)
        await t.click("#loupeClose", dur=1.0)
        await t.hold(0.5)
        await t.click("#homeView", dur=0.9)
        await t.hold(1.4)
        t.mark("spin")
        t.caption("실제 영상으로 보기: 실제로 찍힌 장면을 넘겨 보며 같은 자리를 빨간 윤곽으로 확인합니다.", *SPIN)
        await t.click(".modes button[data-mode='spin']", dur=1.0)
        await t.hold(2.0)
        o = await spin_outline_point(t, spot["id"])
        if o:
            await t.move(o["x"] + 26, o["y"] + 22, dur=0.8)
            await t.hold(1.2)
        sx, sy = await t.point(".spinframe", 0.55, 0.5)
        await t.move(sx, sy, dur=0.7)
        t.caption("좌우로 끌면 기기 둘레를 돌고, 위아래로 끌면 찍은 높이가 바뀝니다.", *SPIN)
        await t.drag(-520, 0, dur=4.0, ease=False)
        await t.hold(0.8)
        await t.drag(0, -130, dur=1.0)
        await t.hold(0.6)
        await t.drag(300, 0, dur=2.4, ease=False)
        await t.hold(1.2)
        t.mark("back3d")
        t.caption("3D로 돌아가면 마지막으로 본 장면을 찍은 방향에서 모델을 봅니다.", *SPIN)
        await t.click(".modes button[data-mode='model']", dur=0.9)
        await t.hold(2.6)
        t.caption("표면 텍스처로 바뀌었던 모습을 다시 실물처럼 보기로 돌려 둡니다.", *REAL)
        await t.click("#showReal", dur=1.0)
        await t.hold(1.2)
        # end on a fixed view, the back turned about 45 degrees (a drag of the canvas height is a full turn)
        await t.click("#viewBack", dur=0.9)
        await t.hold(1.3)
        await turn(t, 105, -28, dur=2.8, at=(0.45, 0.6))
        await t.hold(2.4)
        t.mark("end")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ipad")
    asyncio.run(main(ap.parse_args().name))
