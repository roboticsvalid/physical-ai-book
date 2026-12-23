"""블록이 컨베이어에 실려 흘러가는 책상."""
from pathlib import Path
import mujoco
import numpy as np
from arm import Arm
from expert import CLOSE, OPEN, smooth
from ik import solve
from stack import angle

HIGH = 0.004                                                     # 벨트의 두께(m)

class Belt(Arm):
    def __init__(self, scene="table.xml"):
        spec = mujoco.MjSpec.from_file(str(Path(__file__).parent / "so101" / scene))
        belt = spec.worldbody.add_body(name="belt", pos=[0.205, 0.1, HIGH / 2])
        # 오른쪽으로 미끄러지는 긴 판
        belt.add_joint(name="belt", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0])
        belt.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.055, 0.45, HIGH / 2],
            rgba=[0.25, 0.28, 0.33, 1],
            mass=5,
            contype=2,
            conaffinity=2,
        )
        for k in range(-11, 12):                                 # 움직이는 것이 보이게 줄무늬를 넣는다
            belt.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.055, 0.003, HIGH / 2 + 0.0002],
                pos=[0, k * 0.04, 0],
                rgba=[0.45, 0.5, 0.57, 1],
                contype=0,
                conaffinity=0,
                mass=0,
            )
        spec.geom("block").conaffinity = 3                       # 블록은 책상과 벨트 모두에 닿는다
        spec.geom("goal").pos = [0.31, -0.02, 0.001]
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.size, self.renderers = (96, 128), {}
        self.site, self.goal = self.model.site("gripperframe").id, self.model.geom("goal").pos.copy()
        self.block, self.wheel = (
            self.model.joint("block").qposadr[0],
            self.model.joint("belt").dofadr[0],
        )
        self.speed = 0.0

    def reset(self, seed=None):
        """블록이 왼쪽에서 출발한다. 벨트의 빠르기는 매번 다르다(초속 0~5cm)."""
        rng = np.random.default_rng(seed)
        self.speed = 0.0
        super().reset(seed, block=(rng.uniform(0.18, 0.23), rng.uniform(0.09, 0.14)))
        self.data.qpos[self.block + 2] += HIGH
        self.speed = rng.uniform(0, 0.05)
        for _ in range(4):
            self.step(self.data.ctrl.copy())

    def step(self, action):
        self.before = self.block_pos()                           # 한 순간 전의 자리를 기억해 둔다
        self.data.ctrl[:] = np.clip(action, *self.model.actuator_ctrlrange.T)
        for _ in range(10):
            self.data.qvel[self.wheel] = self.speed              # 벨트는 정해진 빠르기로 돈다
            mujoco.mj_step(self.model, self.data)

def plan(arm):
    """집을 순간에 블록이 와 있을 자리로 미리 가서, 쥐는 동안 함께 움직인다."""
    (x, y, _), turn, low = arm.block_pos(), angle(arm, arm.block), 0.012 + HIGH
    at, goal = lambda tick: y - arm.speed * tick / 20, arm.goal[:2]
    stops = [
        ((x, at(16), 0.06), turn, OPEN, 16),
        ((x, at(28), low), turn, OPEN, 12),
        ((x, at(36), low), turn, CLOSE, 8),
        ((x, at(42), 0.06), turn, CLOSE, 10),
        ((*goal, 0.06), 0, CLOSE, 20),
        ((*goal, 0.02), 0, CLOSE, 10),
        ((*goal, 0.02), 0, OPEN, 6),
        ((*goal, 0.07), 0, OPEN, 8),
    ]
    path, now = [], arm.data.ctrl.copy()
    for spot, turned, grip, n in stops:
        to = np.append(solve(arm, np.array(spot), turned)[0], grip)
        path.append(smooth(now, to, n))
        now = to
    return np.vstack(path)
