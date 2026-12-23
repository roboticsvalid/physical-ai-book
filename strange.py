"""낯선 모습에서 정책을 시험한다."""
import numpy as np
from arm import Arm
from rollout import run
from vary import Vary

CASES = {
    "처음 모습": (0, 0, 0), "조명만": (1, 0, 0), "색만": (0, 1, 0), "카메라만": (0, 0, 1),
    "모두": (1, 1, 1),
}

def strange(policy, episodes=20):
    arm = Arm()
    vary, table = Vary(arm), {}
    for name, how in CASES.items():
        wins = 0
        for seed in range(episodes):
            vary.shuffle(np.random.default_rng(seed), *how)
            wins += run(policy, seed, 10, arm=arm)
        table[name] = wins / episodes
        print(f"  {name}: {table[name]:.0%}", flush=True)
    return table
