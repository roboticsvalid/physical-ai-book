"""집으려는 순간 블록이 다른 자리로 옮겨지는 사고."""
import mujoco
import numpy as np
from arm import Arm
from rollout import run

def snatch(arm, t):
    """22번째 명령 뒤에 블록을 다른 자리로 옮긴다."""
    if t == 22:
        spot = arm.data.qpos[arm.block:arm.block + 2]
        # 시범 범위 안의 다른 자리
        spot[:] = 0.17 + (spot[0] - 0.13) % 0.08, 0.02 + (spot[1] + 0.035) % 0.11
        mujoco.mj_forward(arm.model, arm.data)

def test(policy, watch=None, episodes=100):
    arm = Arm()
    return np.mean([run(policy, seed, 10, ticks=180, arm=arm, watch=watch) for seed in range(episodes)])
