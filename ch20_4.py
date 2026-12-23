import numpy as np
import torch
from arm import Arm
from bc import Policy
from demos import collect
from rollout import run

arm, policy, seer = Arm(), Policy(*collect(10), chunk=20), torch.load("seer.pt", weights_only=False)
policy.fit()
truth, shots = [], []
for seed in range(100):
    truth.append(run(policy, seed, 10, arm=arm))
    shots.append(arm.image("front"))                             # 끝난 화면 한 장
truth, said = np.array(truth), seer.sure(np.array(shots)) > 0.5
print(
    f"진짜 성공률 {truth.mean():.0%}, 판정기가 말한 성공률 {said.mean():.0%}, "
    f"두 판정이 같은 비율 {np.mean(truth == said):.0%}"
)
# 진짜 성공률 62%, 판정기가 말한 성공률 62%, 두 판정이 같은 비율 100%
