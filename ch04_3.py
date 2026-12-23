from arm import Arm
from expert import plan

arm, wins = Arm(), 0
for seed in range(100):
    arm.reset(seed)                                          # seed마다 블록의 자리와 각도가 다르다
    for action in plan(arm):
        arm.step(action)
    wins += arm.success()
print("성공", wins, "/ 100")
# 성공 100 / 100
