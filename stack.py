"""빨간 블록을 초록 블록 위에 쌓는 과제: 시범자, 관측, 성공 판정."""
import numpy as np
from expert import CLOSE, OPEN, smooth
from ik import solve
from two import TwoArm

def angle(arm, place):
    """블록이 돌아가 있는 각도. 네모라서 90도마다 같다."""
    w = arm.data.qpos[place + 3:place + 7]
    return (2 * np.arctan2(w[3], w[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4

def plan(arm):
    red, green = arm.where.values()
    r, g, turn = (
        arm.data.qpos[red : red + 2].copy(),
        arm.data.qpos[green : green + 2].copy(),
        angle(arm, red),
    )
    stops = [
        (r, 0.07, turn, OPEN, 16),
        (r, 0.012, turn, OPEN, 14),
        (r, 0.012, turn, CLOSE, 8),
        (r, 0.08, turn, CLOSE, 12),
        (g, 0.08, 0, CLOSE, 18),
        (g, 0.040, 0, CLOSE, 14),
        (g, 0.040, 0, OPEN, 8),
        (g, 0.09, 0, OPEN, 12),
    ]
    path, now = [], arm.data.ctrl.copy()
    for spot, height, turned, grip, n in stops:
        to = np.append(solve(arm, np.array([*spot, height]), turned)[0], grip)
        path.append(smooth(now, to, n))
        now = to
    return np.vstack(path)

def see(arm):
    return np.concatenate(
        [arm.state()] + [arm.data.qpos[p : p + 3] for p in arm.where.values()]
    ).astype(np.float32)

def done(arm):
    red, green = (arm.data.qpos[p:p + 3] for p in arm.where.values())
    # 한 층 위에, 가운데가 맞게
    return bool(red[2] > 0.03 and np.linalg.norm(red[:2] - green[:2]) < 0.015)

def collect(episodes, first_seed=1000):
    """성공한 시범만 episodes번 모은다. 시도한 횟수도 함께 돌려준다."""
    arm, rows, count, tried = TwoArm(), [], 0, 0
    while count < episodes:
        arm.reset(first_seed + tried)
        tried, new = tried + 1, []
        for action in plan(arm):
            new.append((see(arm), action, count))
            arm.step(action)
        if done(arm):
            rows, count = rows + new, count + 1
    obs, act, eps = zip(*rows)
    return (np.array(obs), np.array(act, np.float32), np.array(eps)), tried
