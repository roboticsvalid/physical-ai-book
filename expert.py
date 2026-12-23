"""블록의 위치를 알고 움직이는 시범자. 관절 목표를 1/20초마다 하나씩 내놓는다."""
import numpy as np
from arm import HOME
from ik import solve

OPEN, CLOSE = 0.7, -0.05

def smooth(a, b, n):
    """a에서 b까지 n번에 나눠 가되, 천천히 출발해 천천히 멈춘다."""
    s = np.arange(1, n + 1)[:, None] / n
    return a + (b - a) * s * s * (3 - 2 * s)

def plan(arm, goal=None, start=HOME):
    """start 자세에서 출발해 블록을 집어 goal(기본은 파란 원)에 놓는 길을 만든다."""
    x, y = arm.block_pos()[:2]
    gx, gy = arm.goal[:2] if goal is None else goal
    w = arm.data.qpos[arm.block + 3:arm.block + 7]
    # 네모는 90도마다 같은 모양이다
    turn = (2 * np.arctan2(w[3], w[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    at = lambda x, y, z, t=0.0: solve(arm, np.array([x, y, z]), t)[0]
    over, on = at(x, y, 0.06, turn), at(x, y, 0.012, turn)
    stops = [
        (over, OPEN, 16),
        (on, OPEN, 12),
        (on, CLOSE, 8),
        (over, CLOSE, 10),
        (at(gx, gy, 0.06), CLOSE, 20),
        (at(gx, gy, 0.02), CLOSE, 10),
        (at(gx, gy, 0.02), OPEN, 6),
        (HOME[:5], OPEN, 16),
    ]
    path, now = [], start
    for joints, grip, n in stops:
        path.append(smooth(now, np.append(joints, grip), n))
        now = path[-1][-1]
    return np.vstack(path)
