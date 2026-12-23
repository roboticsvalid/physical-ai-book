"""서랍을 열어 블록을 넣고 닫는 과제: 장면, 시범자, 관측, 성공 판정."""
from pathlib import Path
import numpy as np
from arm import HOME, Arm
from expert import CLOSE, OPEN, smooth
from ik import solve
from stack import angle

class Drawer(Arm):
    def __init__(self, xml=None):
        super().__init__(xml=xml or Path(__file__).parent / "so101" / "drawer.xml")
        self.slide = self.model.joint("drawer").qposadr[0]
        self.cabinet = self.model.body("cabinet").id

    def reset(self, seed=None):
        """서랍장을 좌우로 조금 옮기고, 블록을 오른쪽 책상에 놓는다."""
        rng = np.random.default_rng(seed)
        self.model.body_pos[self.cabinet, 1] = rng.uniform(0.0, 0.05)
        super().reset(seed, block=(rng.uniform(0.17, 0.24), rng.uniform(-0.14, -0.07)))

    def where(self):
        """서랍장의 좌우 자리와 서랍이 열린 길이(m)."""
        return self.model.body_pos[self.cabinet, 1], self.data.qpos[self.slide]

    def done(self):
        """블록이 서랍 안에 있고 서랍이 닫혀 있으면 True."""
        (x, y, z), (side, opened) = self.block_pos(), self.where()
        return bool(0.275 < x < 0.36 and abs(y - side) < 0.05 and z < 0.04 and opened < 0.015)

def plan(arm):
    (x, y), turn, side = arm.block_pos()[:2], angle(arm, arm.block), arm.where()[0]
    knob, pull = 0.265, 0.075
    # 손잡이를 쥐고
    stops = [
        ((knob, side, 0.07), 0, OPEN, 16),
        ((knob, side, 0.025), 0, OPEN, 12),
        ((knob, side, 0.025), 0, CLOSE, 8),
        # 당겨 연다
        ((knob - pull, side, 0.025), 0, CLOSE, 20),
        ((knob - pull, side, 0.025), 0, OPEN, 6),
        # 블록으로 가서
        ((knob - pull, side, 0.08), 0, OPEN, 10),
        ((x, y, 0.07), turn, OPEN, 16),
        ((x, y, 0.012), turn, OPEN, 12),
        # 집어 옮기고
        ((x, y, 0.012), turn, CLOSE, 8),
        ((x, y, 0.08), turn, CLOSE, 12),
        ((0.24, side, 0.08), 0, CLOSE, 18),
        # 서랍에 넣는다
        ((0.24, side, 0.04), 0, CLOSE, 8),
        ((0.24, side, 0.04), 0, OPEN, 6),
        ((0.24, side, 0.08), 0, OPEN, 8),
        # 밀어서 닫는다
        ((0.155, side, 0.08), 0, CLOSE, 14),
        ((0.155, side, 0.03), 0, CLOSE, 10),
        ((0.262, side, 0.03), 0, CLOSE, 20),
        ((0.23, side, 0.08), 0, CLOSE, 10),
    ]
    path, now = [], arm.data.ctrl.copy()
    for spot, turned, grip, n in stops:
        to = np.append(solve(arm, np.array(spot), turned)[0], grip)
        path.append(smooth(now, to, n))
        now = to
    return np.vstack(path)

def see(arm):
    return np.concatenate([arm.state(), arm.block_pos(), arm.where()]).astype(np.float32)

def score(policy, look=see, episodes=50):
    """정책에게 서랍 일을 맡겨 성공률을 잰다."""
    arm, wins = Drawer(), 0
    for seed in range(episodes):
        arm.reset(seed)
        for _ in range(0, 280, 10):
            for action in policy.act(look(arm))[:10]:
                arm.step(action)
        wins += arm.done()
    return wins / episodes
