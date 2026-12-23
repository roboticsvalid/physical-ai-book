import numpy as np
import torch
from arm import Arm
from rollout import run

policy, arm = torch.load("bc_1.pt", weights_only=False), Arm()
for seed in range(5):
    path = []
    ok = run(policy, seed, arm=arm, watch=lambda a, t: path.append(a.tip()))
    path = np.array(path) * 1000
    arm.reset(seed)
    near = np.linalg.norm(path[:, :2] - arm.block_pos()[:2] * 1000, axis=1).min()
    print(
        f"{seed}번: {'성공' if ok else '실패'}, 옆으로 가장 가까울 때 {near:.0f}mm, "
        f"마지막 1초에 움직인 거리 {np.ptp(path[-20:], axis=0).max():.1f}mm"
    )
# 0번: 실패, 옆으로 가장 가까울 때 1mm, 마지막 1초에 움직인 거리 0.5mm
# 1번: 실패, 옆으로 가장 가까울 때 5mm, 마지막 1초에 움직인 거리 0.0mm
# 2번: 실패, 옆으로 가장 가까울 때 1mm, 마지막 1초에 움직인 거리 1.4mm
# 3번: 실패, 옆으로 가장 가까울 때 2mm, 마지막 1초에 움직인 거리 0.6mm
# 4번: 실패, 옆으로 가장 가까울 때 2mm, 마지막 1초에 움직인 거리 0.4mm
