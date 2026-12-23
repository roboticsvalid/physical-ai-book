"""크기가 매번 다른 블록을 옮기는 과제."""
import mujoco
import numpy as np
from arm import HOME, Arm
from expert import CLOSE, smooth
from ik import solve
from stack import angle

class Sized(Arm):
    """wide를 정해 주면 그 크기로, 아니면 1.5~4cm 가운데 무작위로 놓는다."""
    def __init__(self, xml=None):
        super().__init__(xml=xml)
        self.shape, self.body, self.fixed, self.wide = (
            self.model.geom("block"), self.model.body("block").id, None, 0.025,
        )

    def reset(self, seed=None, block=None):
        self.wide = self.fixed or np.random.default_rng([seed or 0, 7]).uniform(0.015, 0.04)
        self.shape.size[:] = self.wide / 2
        self.model.body_mass[self.body] = 0.02 * (self.wide / 0.025) ** 3
        mujoco.mj_setConst(self.model, self.data)                # 바뀐 무게로 다시 계산하게 한다
        super().reset(seed, block)
        self.data.qpos[self.block + 2] = self.wide / 2
        mujoco.mj_step(self.model, self.data, 20)

    def success(self):
        spot = self.block_pos()
        return bool(np.hypot(*(spot[:2] - self.goal[:2])) < 0.045 and spot[2] < self.wide / 2 + 0.008)

def plan(arm):
    """크기에 맞춰 집게를 벌리고 높이를 정한다."""
    (x, y), turn, wide = arm.block_pos()[:2], angle(arm, arm.block), arm.wide
    wide_open, up, goal = np.clip(0.7 + (wide - 0.025) * 22, 0.4, 1.3), 0.05 + wide / 2, arm.goal[:2]
    stops = [
        ((x, y, up), turn, wide_open, 16),
        ((x, y, 0.012), turn, wide_open, 12),
        ((x, y, 0.012), turn, CLOSE, 8),
        ((x, y, up), turn, CLOSE, 10),
        ((*goal, up), 0, CLOSE, 20),
        ((*goal, 0.018), 0, CLOSE, 10),
        ((*goal, 0.018), 0, wide_open, 6),
        ((*goal, up + 0.02), 0, wide_open, 8),
    ]
    path, now = [], arm.data.ctrl.copy()
    for spot, turned, grip, n in stops:
        to = np.append(solve(arm, np.array(spot), turned)[0], grip)
        path.append(smooth(now, to, n))
        now = to
    path.append(smooth(now, HOME, 10))
    return np.vstack(path)

def collect(arm, episodes=150):
    from demos import observe
    rows, count, tried = [], 0, 0
    while count < episodes:
        arm.reset(1000 + tried)
        tried, new = tried + 1, []
        for action in plan(arm):
            new.append((observe(arm), action, count))
            arm.step(action)
        if arm.success():
            rows, count = rows + new, count + 1
    obs, act, eps = zip(*rows)
    return np.array(obs), np.array(act, np.float32), np.array(eps)
