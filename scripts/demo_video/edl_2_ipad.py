"""Demo video 2: the team's real iPad Pro 13" recording, opened from the results list as anyone with
the link sees it: the realistic view, a defect, the real-video view."""
from compose import zoom_in_out

OUT = "flawmap_demo_2_ipad.mp4"
TITLE = {"kicker": "데모 2", "title": "아이패드 프로 13\", 팀이 실제로 찍은 영상",
         "sub": "나무 바닥에 놓고 화면과 뒷면을 한 번씩 찍었습니다. 보드와 도면 없이 촬영본에서 잰 판 모양 모델로 확인한 결과를 링크를 받은 사람의 화면으로 봅니다.",
         "parts": [["목록", "검수 결과 목록에서 열기"], ["3D", "실물처럼 보기와 표면 텍스처, 지금 방향의 실제 장면"],
                   ["하자", "확대 사진, 실제 장면, 실제 영상으로 보기"]],
         "foot": "데모 서비스 화면을 그대로 녹화했습니다."}
END = {"title": "찍은 영상 하나로 하는 물건 상태 검수",
       "sub": "flawmap 데모 서비스",
       "parts": [["실물처럼", "찍힌 반사와 실제 프레임으로 그려, 돌려 봐도 실제 기기처럼 보입니다."],
                 ["근거", "하자 후보마다 확대 사진과 그 하자가 찍힌 실제 장면을 함께 봅니다."],
                 ["실제 영상", "3D와 실제 영상을 오가며 같은 자리를 확인합니다."]]}
LOUPE = (1013, 484)
PANEL_TOP = ("detail", 0.5, 0.2)

SEGMENTS = [
    {"card": TITLE, "dur": 5.0},
    {"take": "ipad", "a": "home", "b": "end", "xfade": 0.5,
     "zoom": zoom_in_out(("loupe", 0.0), LOUPE, 1.55, 5.0) + zoom_in_out(("detail", 0.0), PANEL_TOP, 1.6, 1.4, ease=0.7)},
    {"card": END, "dur": 5.5, "xfade": 0.6, "fade_out": 0.8},
]
