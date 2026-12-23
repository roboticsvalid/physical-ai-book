from collections import Counter
import numpy as np
from arm import Arm
from bc import Policy
from demos import collect
from rollout import run

def reason(policy, seed, arm):
    """어디까지 해냈는지로 실패를 나눈다."""
    height, near = [], []
    def watch(a, t):
        height.append(a.block_pos()[2])
        near.append(np.linalg.norm(a.tip() - a.block_pos()))
    if run(policy, seed, 10, arm=arm, watch=watch):
        return "성공"
    if min(near) > 0.03:
        return "블록에 다가가지 못함"
    if max(height) < 0.03:
        return "집지 못함"
    return "옮기다 떨어뜨리거나 원을 벗어남"

arm, policy = Arm(), Policy(*collect(10), chunk=20)
policy.fit()
fails = Counter(reason(policy, seed, arm) for seed in range(100))
for name, count in fails.most_common():
    print(f"{name}: {count}번")
# 성공: 62번
# 집지 못함: 27번
# 블록에 다가가지 못함: 10번
# 옮기다 떨어뜨리거나 원을 벗어남: 1번
