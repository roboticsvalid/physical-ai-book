"""책 전체에서 쓰는 SO-101 시뮬레이션. 책상 위 블록을 집어 파란 원으로 옮긴다."""
from pathlib import Path
import mujoco
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HOME = np.array([0.0, -1.2, 1.2, 1.0, 0.0, 0.3])       # 팔을 접고 손끝을 아래로 둔 시작 자세(라디안)
FPS = 20                                               # 1초에 20번 관측하고 명령한다

class Arm:
    def __init__(self, size=(96, 128), xml=None):
        self.model = mujoco.MjModel.from_xml_path(
            str(xml or Path(__file__).parent / "so101" / "table.xml")
        )
        self.data = mujoco.MjData(self.model)
        self.size, self.renderers = size, {}
        self.site = self.model.site("gripperframe").id
        self.block = self.model.joint("block").qposadr[0]
        self.goal = self.model.geom("goal").pos.copy()

    def reset(self, seed=None, block=None):
        """팔을 시작 자세로, 블록을 무작위 자리로 돌려놓는다. seed가 같으면 자리도 같다."""
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = self.data.ctrl[:6] = HOME
        x, y = block if block is not None else (rng.uniform(0.17, 0.25), rng.uniform(0.02, 0.13))
        turn = rng.uniform(-0.4, 0.4)
        self.data.qpos[self.block : self.block + 7] = [
            x, y, 0.0125, np.cos(turn / 2), 0, 0, np.sin(turn / 2),
        ]
        mujoco.mj_step(self.model, self.data, 20)      # 블록이 책상에 자리 잡게 잠깐 기다린다

    def step(self, action):
        """관절 목표 6개(라디안)를 주고 1/20초를 흘려보낸다."""
        self.data.ctrl[:] = np.clip(action, *self.model.actuator_ctrlrange.T)
        mujoco.mj_step(self.model, self.data, round(1 / FPS / self.model.opt.timestep))

    def state(self):
        """지금 관절 각도 6개."""
        return self.data.qpos[:6].copy()

    def image(self, camera="front", size=None):
        """카메라 화면을 (세로, 가로, 3) RGB 사진으로 돌려준다."""
        size = size or self.size
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, *size)
        self.renderers[size].update_scene(self.data, camera)
        return self.renderers[size].render()

    def tip(self):
        """집게 끝의 위치(m)."""
        return self.data.site_xpos[self.site].copy()

    def block_pos(self):
        """블록 가운데의 위치(m)."""
        return self.data.qpos[self.block:self.block + 3].copy()

    def success(self):
        """블록이 파란 원 안에서 책상에 닿아 있으면 True."""
        p = self.block_pos()
        return bool(np.hypot(*(p[:2] - self.goal[:2])) < 0.045 and p[2] < 0.02)
