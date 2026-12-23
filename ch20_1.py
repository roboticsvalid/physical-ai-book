import numpy as np
import mujoco
from arm import HOME, Arm
from vary import Vary

arm, rng, images, answers = Arm(), np.random.default_rng(0), [], []
vary = Vary(arm)
for number in range(1300):
    kind, turn = rng.random(), rng.uniform(0, 2 * np.pi)
    far = rng.uniform(0, 0.04) if kind < 0.5 else rng.uniform(0.05, 0.09)      # 원 안, 또는 원 바로 밖
    spot = arm.goal[:2] + far * np.array([np.cos(turn), np.sin(turn)])
    if kind > 0.85:
        spot = rng.uniform([0.17, -0.05], [0.25, 0.13])                        # 아예 다른 곳
    vary.shuffle(rng)
    arm.reset(number, block=spot)
    arm.data.qpos[:6] = HOME + rng.normal(0, 0.05, 6)                          # 팔도 조금씩 다른 자세로
    mujoco.mj_forward(arm.model, arm.data)
    images.append(arm.image("front"))
    answers.append(arm.success())
np.savez("data/judge.npz", images=np.array(images), answers=np.array(answers))
print("사진", len(images), "장, 성공", f"{np.mean(answers):.0%}")
# 사진 1300 장, 성공 48%
