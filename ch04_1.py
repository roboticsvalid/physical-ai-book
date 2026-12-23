import numpy as np
from arm import Arm
from ik import solve

arm = Arm()
for close in [0.3, 0.2, 0.15, 0.1, -0.05]:
    arm.reset(seed=0, block=(0.22, 0.08))
    x, y = arm.block_pos()[:2]
    down, up = (solve(arm, np.array([x, y, z]))[0] for z in (0.012, 0.06))
    for joints, grip in [(up, 0.7), (down, 0.7), (down, close), (up, close)]:
        for _ in range(20):
            arm.step(np.append(joints, grip))
    print(
        f"집게 목표 {close:+.2f}: 힘 {abs(arm.data.actuator_force[5]):.1f}, "
        f"블록 높이 {arm.block_pos()[2] * 100:.1f}cm"
    )
# 집게 목표 +0.30: 힘 0.0, 블록 높이 1.2cm
# 집게 목표 +0.20: 힘 0.0, 블록 높이 1.2cm
# 집게 목표 +0.15: 힘 0.0, 블록 높이 1.2cm
# 집게 목표 +0.10: 힘 1.9, 블록 높이 6.1cm
# 집게 목표 -0.05: 힘 2.9, 블록 높이 6.1cm
