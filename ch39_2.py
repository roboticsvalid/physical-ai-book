import numpy as np
from expert import CLOSE, OPEN, smooth
from ik import solve
from two import TwoArm

def stack(arm):
    """빨간 블록을 집어 초록 블록 위에 놓는 길을 만든다."""
    path, now = [], arm.data.ctrl.copy()
    def go(spot, z, grip, n):
        nonlocal now
        joints = solve(arm, np.array([*spot, z]))[0]
        path.append(smooth(now, np.append(joints, grip), n))
        now = path[-1][-1]
    red, green = (arm.data.qpos[p:p + 2].copy() for p in arm.where.values())
    go(red, 0.07, OPEN, 16)
    go(red, 0.012, OPEN, 14)
    go(red, 0.012, CLOSE, 8)
    go(red, 0.08, CLOSE, 12)
    go(green, 0.08, CLOSE, 18)
    go(green, 0.042, CLOSE, 14)
    go(green, 0.042, OPEN, 8)
    go(green, 0.09, OPEN, 12)
    return np.vstack(path)

arm, wins = TwoArm(), 0
for seed in range(50):
    arm.reset(seed)
    for action in stack(arm):
        arm.step(action)
    red, green = (arm.data.qpos[p:p + 3] for p in arm.where.values())
    wins += red[2] > 0.03 and np.linalg.norm(red[:2] - green[:2]) < 0.015   # 한 층 위에, 가운데가 맞게
print(f"쌓기 시범 {wins}/50 성공")
# 쌓기 시범 37/50 성공
