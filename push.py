"""블록을 집지 않고 민다. how = (비끼는 정도, 트는 정도, 더 미는 정도), 모두 0이면 원 쪽으로 곧장."""
import numpy as np
from expert import smooth
from ik import solve

def push(arm, how, watch=None):
    block, goal = arm.block_pos()[:2], arm.goal[:2]
    aim = np.arctan2(*(goal - block)[::-1]) + how[1] * 0.5
    ahead, side = np.array([np.cos(aim), np.sin(aim)]), np.array([-np.sin(aim), np.cos(aim)])
    start = block - ahead * 0.035 + side * how[0] * 0.02         # 블록 3.5cm 뒤에서 출발
    far = np.linalg.norm(goal - block) + 0.015 + how[2] * 0.04
    stops = [(start, 0.06, 12), (start, 0.012, 8), (start + ahead * far / 2, 0.012, 8),
             (start + ahead * far, 0.012, 8), (start + ahead * far, 0.06, 6)]
    now = arm.data.ctrl.copy()
    for spot, height, n in stops:
        to = np.append(solve(arm, np.array([*spot, height]), steps=60)[0], -0.05)   # 집게는 닫은 채로
        for action in smooth(now, to, n):
            arm.step(action)
            if watch:
                watch(arm)
        now = to

def left(arm):
    """원까지 남은 거리(m)."""
    return np.linalg.norm(arm.block_pos()[:2] - arm.goal[:2])
