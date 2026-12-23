import mujoco
import torch
from drawer import Drawer
from helper import Helper

arm = Drawer()
arm.reset(3)
robot = Helper(arm, torch.load("skills.pt", weights_only=False))
events = {
    0: "그거 좀 해 줘", 20: "책상 좀 치워 줘", 120: "서랍 닫힘", 400: "서랍 열어", 460: "잠깐 멈춰!",
}
while robot.t < 520:
    for when in [w for w in events if robot.t <= w < robot.t + 10]:
        if events[when] == "서랍 닫힘":                            # 사람이 몰래 서랍을 닫는다
            arm.data.qpos[arm.slide] = 0
            mujoco.mj_forward(arm.model, arm.data)
            robot.say("(누가 서랍을 닫음)")
        else:
            robot.hear(events[when])
    robot.tick()
print("안전장치가 막은 횟수:", robot.guard.count)
#    0.0초  들음 '그거 좀 해 줘' → 되묻기: 정리할까요, 열까요, 닫을까요?
#    1.0초  들음 '책상 좀 치워 줘' → 정리
#    1.0초  기술 시작: 열기 (1번째)
#    5.5초  기술 시작: 넣기 (1번째)
#    6.0초  (누가 서랍을 닫음)
#    6.0초  기술 시작: 열기 (2번째)
#   10.0초  기술 시작: 넣기 (2번째)
#   14.5초  기술 시작: 닫기 (1번째)
#   17.0초  끝: 정리
#   20.0초  들음 '서랍 열어' → 열기
#   20.0초  기술 시작: 열기 (1번째)
#   23.0초  들음 '잠깐 멈춰!' → 멈춤
# 안전장치가 막은 횟수: 79
