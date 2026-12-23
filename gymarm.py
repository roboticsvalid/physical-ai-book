"""강화학습용 환경: 집게 끝을 블록 위 6cm 자리로 보낸다."""
import gymnasium as gym
import numpy as np
from arm import HOME, Arm

class Reach(gym.Env):
    observation_space = gym.spaces.Box(-9, 9, (14,))
    action_space = gym.spaces.Box(-1, 1, (5,))                   # 관절 5개를 이번에 얼마나 돌릴지

    def __init__(self, seed=0):
        self.arm, self.rng = Arm(), np.random.default_rng(seed)

    def look(self):
        tip = self.arm.tip()
        parts = [self.arm.state()[:5] - HOME[:5], self.goal * 5, tip * 5, (self.goal - tip) * 10]
        return np.concatenate(parts).astype(np.float32)          # 크기가 비슷해지도록 곱해 준다

    def reset(self, seed=None, options=None):
        self.arm.reset(int(self.rng.integers(1 << 30)))
        self.goal, self.t = self.arm.block_pos() * [1, 1, 0] + [0, 0, 0.06], 0
        return self.look(), {}

    def step(self, action):
        target = self.arm.data.ctrl.copy()
        target[:5] += np.clip(action, -1, 1) * 0.08              # 한 번에 최대 0.08라디안
        self.arm.step(target)
        self.t += 1
        gap = np.linalg.norm(self.goal - self.arm.tip())
        score = -10 * gap + (gap < 0.01)                         # 멀면 벌점, 1cm 안이면 상
        return self.look(), float(score), False, self.t >= 40, {"gap": gap}
