import torch
from arm import Arm
from bc import Policy
from demos import collect
from rollout import run

def push(arm, t):
    """12번째 명령 뒤에 블록을 옆으로 옮긴다."""
    if t == 12:
        arm.data.qpos[arm.block + 1] += 0.03 if arm.block_pos()[1] < 0.075 else -0.02

data, arm = collect(50), Arm()
for chunk, uses in [(20, [1, 5, 10, 20]), (40, [10, 20, 40])]:
    policy = Policy(*data, chunk=chunk)
    policy.fit()
    for use in uses:
        still = sum(run(policy, s, use, arm=arm) for s in range(50)) / 50
        moved = sum(run(policy, s, use, arm=arm, watch=push) for s in range(50)) / 50
        print(f"{chunk}개 예측, {use:2d}개 실행: 그대로 두면 {still:4.0%}, 옮기면 {moved:4.0%}")
# 20개 예측,  1개 실행: 그대로 두면  14%, 옮기면  10%
# 20개 예측,  5개 실행: 그대로 두면  98%, 옮기면  92%
# 20개 예측, 10개 실행: 그대로 두면 100%, 옮기면  84%
# 20개 예측, 20개 실행: 그대로 두면  98%, 옮기면  50%
# 40개 예측, 10개 실행: 그대로 두면 100%, 옮기면  80%
# 40개 예측, 20개 실행: 그대로 두면 100%, 옮기면  48%
# 40개 예측, 40개 실행: 그대로 두면 100%, 옮기면   0%
