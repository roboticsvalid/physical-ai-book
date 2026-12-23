"""두 팔 이어달리기: 첫째 팔이 가운데로 옮겨 놓으면 둘째 팔이 집어 원에 놓는다."""
from pathlib import Path
import mujoco
import numpy as np
from arm import HOME, Arm
from expert import CLOSE, OPEN, smooth
from ik import solve
from stack import angle

GAP, MIDDLE = np.array([0.0, -0.34, 0.0]), np.array([0.21, -0.17])       # 두 팔 사이 거리, 건네는 자리

class Duo(Arm):
    def __init__(self, scene="table.xml"):
        folder = Path(__file__).parent / "so101"
        spec = mujoco.MjSpec.from_file(str(folder / scene))
        other = mujoco.MjSpec.from_file(str(folder / "so101.xml"))
        spec.worldbody.add_frame(pos=GAP).attach_body(other.body("base"), "b_", "")  # 같은 팔을 하나 더
        spec.geom("goal").pos = [0.22, -0.46, 0.001]
        spec.worldbody.add_camera(
            name="wide", pos=[0.98, -0.17, 0.62], xyaxes=[0, 1, 0, -0.62, 0, 0.78], fovy=42
        )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.size, self.renderers = (96, 128), {}
        self.block = self.model.joint("block").qposadr[0]
        self.site, self.goal = self.model.site("gripperframe").id, self.model.geom("goal").pos.copy()
        self.b = self.model.joint("b_shoulder_pan").qposadr[0]

    def reset(self, seed=None, block=None):
        super().reset(seed, block)
        self.data.qpos[self.b:self.b + 6] = HOME
        self.data.ctrl[:] = np.tile(HOME, 2)
        mujoco.mj_step(self.model, self.data, 20)

    def state(self):
        return np.append(self.data.qpos[:6], self.data.qpos[self.b:self.b + 6])

one = Arm()                                                              # 역기구학은 팔 하나로 푼다

def reach(stops, start=HOME):
    path, now = [], start
    for (x, y, z), turn, grip, n in stops:
        to = np.append(solve(one, np.array([x, y, z]), turn)[0], grip)
        path.append(smooth(now, to, n))
        now = to
    return np.vstack(path)

def carry(a, b, turn=0.0):
    """a에서 집어 b에 놓고 물러나는 대본."""
    return [
        ((*a, 0.06), turn, OPEN, 16),
        ((*a, 0.012), turn, OPEN, 12),
        ((*a, 0.012), turn, CLOSE, 8),
        ((*a, 0.06), turn, CLOSE, 10),
        ((*b, 0.06), 0, CLOSE, 20),
        ((*b, 0.016), 0, CLOSE, 10),
        ((*b, 0.016), 0, OPEN, 6),
        ((*b, 0.07), 0, OPEN, 8),
    ]

def plan(arm):
    block, turn = arm.block_pos()[:2], angle(arm, arm.block)
    first = reach(carry(block, MIDDLE, turn))
    first = np.vstack([first, smooth(first[-1], HOME, 14)])
    second = reach(carry(MIDDLE - GAP[:2], arm.goal[:2] - GAP[:2]))      # 둘째 팔의 자리에서 본 좌표
    wait = len(first) - 14 - 8   # 첫째가 물러나는 동안 둘째가 다가온다
    second = np.vstack([np.tile(HOME, (wait, 1)), second])
    first = np.vstack([first, np.tile(HOME, (len(second) - len(first), 1))])
    return np.hstack([first, second])

def score(act, episodes=50):
    """act(arm)이 내놓는 명령 묶음으로 두 팔을 움직여 성공률을 잰다."""
    arm, wins = Duo(), 0
    for seed in range(episodes):
        arm.reset(seed)
        for _ in range(0, 220, 10):
            for action in act(arm)[:10]:
                arm.step(action)
        wins += arm.success()
    return wins / episodes
