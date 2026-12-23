import numpy as np
from arm import Arm
from bc import Policy
from demos import collect
from judge import interval
from rollout import run

arm, table = Arm(), []
for demos in [10, 50]:
    policy = Policy(*collect(demos), chunk=20)
    policy.fit()
    wins = np.array([run(policy, seed, 10, arm=arm) for seed in range(100)])
    table.append(wins)
    low, high = interval(wins.sum(), 100)
    print(f"시범 {demos}번: {wins.mean():.0%} ({low:.0%} ~ {high:.0%})")
a, b = table
print("10번 본 쪽만 성공:", (a & ~b).sum(), "/ 50번 본 쪽만 성공:", (~a & b).sum())
# 시범 10번: 62% (52% ~ 71%)
# 시범 50번: 100% (96% ~ 100%)
# 10번 본 쪽만 성공: 0 / 50번 본 쪽만 성공: 38
