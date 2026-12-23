import numpy as np
from bc import Policy
from judge import interval
from stack import done, see
from two import TwoArm

def score(policy, use=20, episodes=100):
    arm, wins = TwoArm(), 0
    for seed in range(episodes):
        arm.reset(seed)
        for _ in range(0, 160, use):
            for action in policy.act(see(arm))[:use]:
                arm.step(action)
        wins += done(arm)
    return wins

data = tuple(np.load("data/stack.npz").values())
for demos in [30, 100, 300]:
    policy = Policy(*(d[data[2] < demos] for d in data), chunk=20, width=512)
    policy.fit(12000)
    wins = score(policy)
    low, high = interval(wins, 100)
    print(f"시범 {demos}번: {wins}% (진짜 실력은 {low:.0%} ~ {high:.0%})")
# 시범 30번: 52% (진짜 실력은 42% ~ 62%)
# 시범 100번: 77% (진짜 실력은 68% ~ 84%)
# 시범 300번: 84% (진짜 실력은 76% ~ 90%)
