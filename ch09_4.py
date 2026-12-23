import numpy as np
from bc import Policy
from demos import collect
from rollout import score

for episodes in [10, 50, 200]:
    data, rates = collect(episodes), []
    for seed in range(3):
        policy = Policy(*data, seed=seed)
        policy.fit()
        rates.append(score(policy))
    print(f"시범 {episodes:3d}번: 평균 성공률 {np.mean(rates):.0%}")
# 시범  10번: 평균 성공률 9%
# 시범  50번: 평균 성공률 9%
# 시범 200번: 평균 성공률 8%
