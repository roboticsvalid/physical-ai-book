import numpy as np
import torch
from bc import Policy
from boss import slam, steal, work
from drawer import Drawer, see

data, arm = np.load("data/drawer.npz"), Drawer()
whole, skills = Policy(data["obs"], data["act"], data["eps"], chunk=20), torch.load(
    "skills.pt", weights_only=False
)
whole.fit(8000)

def alone(seed, trouble):
    arm.reset(seed)
    for t in range(600):
        if t % 10 == 0:
            if arm.done() and arm.tip()[2] > 0.05:
                break
            chunk = whole.act(see(arm))
        arm.step(chunk[t % 10])
        if trouble:
            trouble(arm, t + 1)
    return arm.done()

for name, trouble in [("평소", None), ("서랍을 닫아 버림", slam), ("블록을 꺼냄", steal)]:
    a = np.mean([alone(seed, trouble) for seed in range(50)])
    b = np.mean([work(arm, skills, seed, trouble)[0] for seed in range(50)])
    print(f"{name}: 정책 하나 {a:.0%}, 두뇌와 기술 {b:.0%}")
# 평소: 정책 하나 100%, 두뇌와 기술 100%
# 서랍을 닫아 버림: 정책 하나 6%, 두뇌와 기술 100%
# 블록을 꺼냄: 정책 하나 12%, 두뇌와 기술 100%
