"""화면 없이 숫자만 담은 시범을 모은다. 관측 = 관절 각도 6개 + 블록 위치 3개."""
import numpy as np
from arm import Arm
from expert import plan

def observe(arm):
    return np.concatenate([arm.state(), arm.block_pos()]).astype(np.float32)

def collect(episodes, first_seed=1000, shake=0.0):
    """(관측, 행동, 에피소드 번호) 배열 세 개를 돌려준다. shake를 주면 팔을 흔든다."""
    arm, rng, rows = Arm(), np.random.default_rng(0), []
    for ep in range(episodes):
        arm.reset(first_seed + ep)
        for action in plan(arm):
            rows.append((observe(arm), action, ep))
            arm.step(action + rng.normal(0, shake, 6))
    obs, act, eps = zip(*rows)
    return np.array(obs), np.array(act, np.float32), np.array(eps)
