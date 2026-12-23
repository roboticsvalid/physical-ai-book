import numpy as np
from arm import Arm
from push import push

arm, rng, asked, moved = Arm(), np.random.default_rng(1), [], []
while len(asked) < 4000:
    arm.reset(0, block=rng.uniform([0.15, -0.12], [0.27, 0.14]))
    before, how = arm.block_pos()[:2], np.clip(rng.normal(size=3), -2, 2)
    push(arm, how)
    asked.append([*before, *how])
    moved.append(arm.block_pos()[:2] - before)
np.savez("data/push.npz", asked=np.float32(asked), moved=np.float32(moved))
print(
    "밀어 본 횟수:",
    len(asked),
    "블록이 5mm 넘게 움직인 비율:",
    f"{np.mean(np.linalg.norm(moved, axis=1) > 0.005):.0%}",
)
# 밀어 본 횟수: 4000 블록이 5mm 넘게 움직인 비율: 85%
