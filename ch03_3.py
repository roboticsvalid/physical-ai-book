import numpy as np
from arm import Arm
from ik import solve

arm = Arm()
arm.reset(seed=0)
target = arm.block_pos() + [0, 0, 0.05]                      # 블록보다 5cm 위
joints, error = solve(arm, target)
for _ in range(30):                                          # 1.5초 동안 그 각도를 명령한다
    arm.step(np.append(joints, 0.7))                         # 마지막 0.7은 집게를 벌린 각도
print("계산이 남긴 오차:", round(error * 1000, 2), "mm")
print("실제 손끝과 목표의 거리:", round(np.linalg.norm(arm.tip() - target) * 1000, 2), "mm")
# 계산이 남긴 오차: 0.0 mm
# 실제 손끝과 목표의 거리: 0.14 mm
