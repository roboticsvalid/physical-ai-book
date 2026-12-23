import numpy as np
import torch
from arm import Arm
from bc import Policy
from demos import observe
from expert import plan
from fix import pack
from flow import Flow
from rollout import run

arm, rows = Arm(), []
spots = {"가": arm.goal[:2], "나": np.array([0.30, -0.05])}
for ep in range(100):
    arm.reset(1000 + ep)
    for action in plan(arm, goal=spots["가나"[ep % 2]]):
        rows.append((observe(arm), action, ep))
        arm.step(action)

def where(policy, seed):
    run(policy, seed, 10, arm=arm)
    near = [name for name, spot in spots.items() if np.linalg.norm(arm.block_pos()[:2] - spot) < 0.045]
    return near[0] if near else "×"

torch.manual_seed(0)
for name, policy in [
    ("행동 묶음(10장)", Policy(*pack(rows), chunk=20)),
    ("흐름 맞추기", Flow(*pack(rows))),
]:
    policy.fit(6000)
    print(name, [("".join(where(policy, seed) for _ in range(5))) for seed in range(8)])
# 행동 묶음(10장) ['가가가가가', '나나나나나', '가가가가가', '가가가가가', '나나나나나', '나나나나나',
#    '가가가가가', '나나나나나']
# 흐름 맞추기 ['가가나나가', '나나나나나', '가가가가나', '가가가가나', '나나나나나', '나나나나나',
#    '가나나나나', '나나나나나']
