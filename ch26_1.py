import numpy as np
import torch
from bc import Policy
from rollout import run
from sized import Sized, collect

arm, result = Sized(), []
for name, fixed in [("2.5cm로만 배움", 0.025), ("여러 크기로 배움", None)]:
    arm.fixed = fixed
    policy = Policy(*collect(arm), chunk=20)
    policy.fit(6000)
    line = []
    for wide in [0.015, 0.02, 0.025, 0.03, 0.035, 0.04]:
        arm.fixed = wide
        line.append(np.mean([run(policy, seed, 10, arm=arm) for seed in range(50)]))
    result.append(line)
    print(f"{name}: " + ", ".join(f"{w}cm {r:.0%}" for w, r in zip([1.5, 2, 2.5, 3, 3.5, 4], line)))
np.save("data/sizes.npy", result)
torch.save(policy, "sized.pt")
# 2.5cm로만 배움: 1.5cm 34%, 2cm 92%, 2.5cm 100%, 3cm 56%, 3.5cm 0%, 4cm 0%
# 여러 크기로 배움: 1.5cm 84%, 2cm 100%, 2.5cm 100%, 3cm 100%, 3.5cm 72%, 4cm 20%
