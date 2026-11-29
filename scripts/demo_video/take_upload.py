"""Take "upload" (or "public"): the request, from the home page to the finished inspection, as the
service really runs it.

    ~/anaconda3/bin/python scripts/demo_video/take_upload.py [--public 2712-37354-8763] [--dry]

Without --public it uploads the synthetic iPhone 12's two recordings (data/upload_zips: cracked
screen and back, chipped and dented frame). With --public it asks for an inspection of that public
video from the request page's list (uCO3D, configs/demo_public.yaml): the teal phone with a cracked
screen on wooden boards, filmed with an ordinary phone. --dry stops before the request is sent.
The owner page's address is kept in takes/<take>/owner_url (owner-only file) for take "result".
"""
from __future__ import annotations

import argparse
import asyncio

from rec import REPO, Take, save_private

ZIPS = {"screen": REPO / "data" / "upload_zips" / "iphone12_demo_screen.zip",
        "back": REPO / "data" / "upload_zips" / "iphone12_demo_back.zip"}
TITLE = "아이폰 12 블랙, 두 면 (가상 촬영 데모)"
TITLE_PUBLIC = "청록 테두리 휴대폰, 액정 금 (공개 영상 데모)"
REQUESTER = "flawmap 팀"


async def main(dry: bool, public: str | None, name: str | None) -> None:
    name = name or ("public" if public else "upload") + ("_dry" if dry else "")
    async with Take(name) as t:
        p = t.page
        await t.goto("/")
        await t.until("() => !/불러오는 중/.test(document.getElementById('heroCap').textContent)", 90)
        await t.hold(3.0)                       # the realistic layer comes in after the model
        await t.start()
        t.mark("home")
        t.caption("물건 둘레를 찍은 영상 하나로 하자의 자리와 크기를 3D 모델 위에 짚어 주는 검수 서비스입니다.", 1, "첫 화면")
        await t.hold(2.5)
        await t.move_to("#heroCanvas", 0.42, 0.52, dur=1.0)
        t.caption("첫 화면의 3D는 실제 검수 결과(팀이 찍은 아이패드)이고, 끌어서 돌려 볼 수 있습니다.", 1, "첫 화면")
        await t.drag(300, 24, dur=1.8)
        await t.hold(2.2)
        await t.click("a.btn.big >> text=검수 요청하기", dur=0.9)
        await p.wait_for_url("**/new")
        await t.until("() => document.querySelectorAll('#device option').length > 1")
        t.mark("form")
        if public:
            t.caption("검수 요청 화면입니다. 찍은 영상(zip)을 올리거나, 아래의 공개 영상으로 해 볼 수 있습니다.", 2, "검수 요청")
            await t.hold(1.6)
            await t.click("#title", 0.3, 0.5, dur=0.9)
            await t.type(TITLE_PUBLIC, delay=0.07)
            await t.hold(0.3)
            await t.click("#requester", 0.3, 0.5, dur=0.6)
            await t.type(REQUESTER, delay=0.07)
            await t.hold(0.6)
            t.mark("public_list")
            t.caption("이번에는 보통 휴대폰으로 나무 판자 위에서 찍은 공개 영상(uCO3D, CC BY 4.0)으로 요청합니다.", 2, "검수 요청")
            top = await p.evaluate("() => document.getElementById('publicSec').getBoundingClientRect().top + scrollY - 150")
            await t.scroll(None, top, dur=1.4)
            await t.hold(0.4)
            btn = f"#publicList button[data-public='{public}']"
            row = p.locator("#publicList li").filter(has=p.locator(f"button[data-public='{public}']"))
            await t.note("public_row", row)
            await t.move_to(row, 0.3, 0.5, dur=1.0)
            await t.hold(1.4)
            if dry:
                await t.move_to(btn, dur=0.8)
                await t.hold(1.5)
                return
            t.mark("submit")
            await t.click(btn, dur=0.8)
        else:
            t.caption("물건 종류와 기종을 고릅니다. 기종을 모르면 '모름'을 고르면 촬영본에서 크기를 재서 추정합니다.", 2, "검수 요청")
            await t.hold(1.8)
            await t.click("#device", dur=0.8)
            await t.hold(0.5)
            await p.select_option("#device", "iphone-12")
            t.log("select", value="iphone-12")
            await t.hold(0.9)
            await t.click("#title", 0.3, 0.5, dur=0.7)
            await t.type(TITLE)
            await t.hold(0.3)
            await t.click("#requester", 0.3, 0.5, dur=0.6)
            await t.type(REQUESTER)
            await t.hold(0.7)
            t.caption("Stray Scanner로 찍은 영상(zip)을 면마다 하나씩 고릅니다. 한 면만 올려도 됩니다.", 2, "검수 요청")
            await t.choose_file("#drop-screen", ZIPS["screen"], dur=0.9)
            await t.hold(1.1)
            await t.choose_file("#drop-back", ZIPS["back"], dur=0.8)
            await t.hold(1.4)
            if dry:
                await t.move_to("#submit", dur=0.8)
                await t.hold(1.5)
                return
            t.mark("submit")
            await t.click("#submit", dur=0.8)
        await p.wait_for_url("**/s/*", timeout=180_000)
        save_private(t, "owner_url", p.url)
        await t.until("() => !document.getElementById('progressSec').hidden || !document.getElementById('doneSec').hidden", 60)
        t.mark("processing")
        t.caption("서버가 차례로 처리합니다. 진행 상황과 남은 시간이 요청한 사람의 화면에 보이고, 화면을 닫아도 처리는 계속됩니다.", 3, "서버 처리")
        if public:
            await t.hold(4.5)
            t.caption("이 영상에는 LiDAR도 기종 도면도 없어, 영상에서 카메라를 맞추고 크기는 폭 71.5 mm로 가정합니다.", 3, "서버 처리")
        await t.move(1500, 700, dur=1.2)
        await t.hold(9.5 if public else 14.0)
        t.mark("processing_rt_end")
        t.caption("영상 읽기, 카메라 위치 찾기, 기기 모델 맞추기, 하자 찾기, 근거 장면 고르기, 실물처럼 보기 만들기", 3, "서버 처리")
        await t.until("() => !document.getElementById('doneSec').hidden || !document.getElementById('failSec').hidden", 3600)
        t.mark("done")
        failed = await p.evaluate("() => !document.getElementById('failSec').hidden")
        if failed:
            t.log("failed")
            await t.hold(3.0)
            return
        t.caption("처리가 끝나면 찾은 하자와 촬영된 면의 비율, 더 찍으면 좋은 곳을 보여 줍니다.", 4, "검수 결과")
        await t.hold(2.5)
        await t.move_to("#tag", 0.5, 0.45, dur=1.0)
        await t.hold(1.6)
        await t.move_to("#dlist li", 0.3, 0.5, dur=0.8)
        for k in range(1, 4):
            await t.move_to("#dlist li", 0.3, 0.5, dur=0.45, nth=k)
            await t.hold(0.35)
        await t.hold(0.8)
        await t.scroll(None, 520, dur=1.4)
        await t.hold(2.2)
        await t.scroll(None, 0, dur=1.2)
        await t.hold(0.6)
        await t.move_to("#viewLink", dur=0.9)
        await t.hold(1.2)
        t.mark("end")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--public", default=None, help="ask for this public video (configs/demo_public.yaml) instead of uploading")
    ap.add_argument("--name", default=None, help="take name (default upload, or public with --public)")
    a = ap.parse_args()
    asyncio.run(main(a.dry, a.public, a.name))
