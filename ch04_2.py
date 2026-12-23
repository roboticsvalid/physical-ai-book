from arm import Arm
from expert import plan

arm = Arm()
arm.reset(seed=3)
path = plan(arm)
print("명령", len(path), "개,", len(path) / 20, "초")
for t, action in enumerate(path):
    arm.step(action)
    if t in (27, 45, 65, 81):
        print(f"{(t + 1) / 20:.1f}초: 블록 높이 {arm.block_pos()[2] * 100:.1f}cm")
print("성공:", arm.success())
# 명령 98 개, 4.9 초
# 1.4초: 블록 높이 1.2cm
# 2.3초: 블록 높이 6.2cm
# 3.3초: 블록 높이 6.1cm
# 4.1초: 블록 높이 1.2cm
# 성공: True
