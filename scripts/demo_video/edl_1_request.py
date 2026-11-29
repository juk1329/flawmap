"""Demo video 1: a request through the service, from the home page to the result and sharing.

The item is a public video (uCO3D 2712-37354-8763, CC BY 4.0): a phone with a teal frame and a cracked
screen, filmed with an ordinary phone on wooden boards. It is asked for from the request page's list of
public videos, processed by the service as any request, and looked at as its requester. Only the wait
for the server is sped up, and the badge says how long it really took.
"""
from compose import zoom_in_out

OUT = "flawmap_demo_1_request.mp4"
TITLE = {"kicker": "데모 1", "title": "검수 요청부터 결과 확인과 공유까지",
         "sub": "보통 휴대폰으로 나무 판자 위에서 찍은, 액정이 깨진 휴대폰의 공개 영상을 서비스에 요청하고 결과를 확인합니다.",
         "parts": [["요청", "첫 화면, 검수 요청, 서버 처리"], ["확인", "3D 결과, 하자의 확대 사진과 실제 장면, 원본 영상, 실제 영상으로 보기"],
                   ["나누기", "링크 공유"]],
         "foot": "데모 서비스 화면을 그대로 녹화했고, 서버 처리를 기다리는 부분만 빨리 감았습니다. 영상: uCO3D 2712-37354-8763 (CC BY 4.0)"}
END = {"title": "찍은 영상 하나로 하는 물건 상태 검수",
       "sub": "flawmap 데모 서비스",
       "parts": [["요청", "영상을 올리거나 고르면 서버가 카메라 위치를 찾고 기기 모델을 맞춰 하자를 찾습니다."],
                 ["확인", "하자마다 확대 사진, 실제 장면, 원본 영상의 그 순간을 보고 3D와 실제 영상을 오가며 확인합니다."],
                 ["나누기", "링크를 받은 사람도 같은 3D 결과와 근거 장면을 읽기 전용으로 봅니다."]],
       "foot": "데모 2에서는 팀이 실제로 찍은 아이패드의 결과를 봅니다."}
TIMELAPSE = {"chapter": 3, "title": "서버 처리",
             "text": "영상 읽기, 카메라 위치 찾기, 기기 모델 맞추기, 하자 찾기, 근거 장면 고르기, 실물처럼 보기 만들기를 차례로 합니다."}
FORM = (800, 470)
SUMMARY = (780, 470)
LOUPE = (1013, 484)        # the loupe beside a picked defect's pin (the pin flies to the canvas centre)

SEGMENTS = [
    {"card": TITLE, "dur": 5.0},
    {"take": "public", "a": "home", "b": "form", "xfade": 0.5},
    {"take": "public", "a": "form", "b": "submit",
     "zoom": [(("form", 1.4), FORM, 1.0), (("form", 2.2), FORM, 1.4), (("public_list", -0.2), FORM, 1.4),
              (("public_list", 0.6), FORM, 1.0), (("public_list", 1.8), "public_row", 1.0), (("public_list", 2.6), "public_row", 1.45),
              (("submit", -0.3), "public_row", 1.45), (("submit", 0.4), "public_row", 1.0)]},
    {"take": "public", "a": "submit", "b": ("processing", 11.0)},
    {"take": "public", "a": ("processing", 11.0), "b": "done", "dur": 8.0, "since": "submit", "caption": TIMELAPSE,
     "badge": "빨리 감기: 실제로는 약 {total_min}분"},
    {"take": "public", "a": "done", "b": "end", "zoom": zoom_in_out(("done", 2.4), SUMMARY, 1.3, 6.2)},
    {"take": "result", "a": "owner", "b": "end",
     "zoom": zoom_in_out(("loupe", 0.0), LOUPE, 1.55, 4.4) + zoom_in_out(("player", 0.0), "player", 1.45, 2.0)
     + zoom_in_out(("loupe2", 0.0), LOUPE, 1.45, 1.4, ease=0.6)},
    {"card": END, "dur": 6.0, "xfade": 0.6, "fade_out": 0.8},
]
