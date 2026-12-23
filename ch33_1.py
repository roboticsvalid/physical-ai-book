import numpy as np
import torch
from drawer import Drawer, see
from skills import begin, ended, learn

arm, skills = Drawer(), {}
for name in ["열기", "넣기", "닫기"]:
    policy, rng, wins = learn(arm, name), np.random.default_rng(99), 0
    for _ in range(50):
        begin(arm, name, rng)
        for _ in range(12):
            for action in policy.act(see(arm))[:10]:
                arm.step(action)
        wins += ended(arm, name)
    skills[name] = policy
    print(f"{name}: 따로 시켜 보면 {wins / 50:.0%}")
torch.save(skills, "skills.pt")
# 열기: 따로 시켜 보면 100%
# 넣기: 따로 시켜 보면 100%
# 닫기: 따로 시켜 보면 100%
