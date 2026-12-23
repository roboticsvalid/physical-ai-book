"""관절의 성질이 다른 로봇을 만들고, 실물의 움직임에 맞는 성질을 찾는다."""
from collections import deque
import numpy as np
from arm import HOME, Arm

class Twin(Arm):
    """power 모터 힘, drag 빠를수록 버티는 힘, stick 멈춰 있으려는 힘(모두 몇 배), late 늦는 칸 수."""
    def __init__(self, power=1.0, drag=1.0, stick=1.0, late=0):
        super().__init__()
        self.model.actuator_gainprm[:, 0] *= power
        self.model.actuator_biasprm[:, 1] *= power
        self.model.dof_damping[:6] *= drag
        self.model.dof_frictionloss[:6] *= stick
        self.late = late
        self.queue = deque()

    def reset(self, seed=None, block=None):
        self.queue = deque([HOME.copy()] * self.late)
        super().reset(seed, block)

    def step(self, action):
        self.queue.append(np.array(action))   # 새 명령은 줄 끝에 서고, 맨 앞의 옛 명령이 나간다
        super().step(self.queue.popleft())

def wave(seconds=6):
    """관절마다 빠르기가 다르게 흔드는 시험 동작."""
    t = np.arange(seconds * 20)[:, None] / 20
    speed, size = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.5]), np.array([0.5, 0.3, 0.3, 0.3, 0.5, 0.15])
    return HOME + size * np.sin(2 * np.pi * speed * t)

def play(arm):
    """시험 동작을 시키고 관절이 실제로 지나간 각도를 적는다."""
    arm.reset(0, block=(0.4, 0.4))
    path = []
    for action in wave():
        arm.step(action)
        path.append(arm.state())
    return np.array(path)
