import numpy as np
from arm import Arm
from expert import plan

arm = Arm()
arm.reset(seed=5)
start = arm.block_pos()[:2]
for lap in range(3):
    for goal in (arm.goal[:2], start):
        for action in plan(arm, goal):
            arm.step(action)
        miss = np.linalg.norm(arm.block_pos()[:2] - goal) * 1000
        print(f"{lap + 1}바퀴, 목표에서 {miss:.1f}mm")
# 1바퀴, 목표에서 3.9mm
# 1바퀴, 목표에서 5.8mm
# 2바퀴, 목표에서 4.7mm
# 2바퀴, 목표에서 5.8mm
# 3바퀴, 목표에서 6.0mm
# 3바퀴, 목표에서 5.9mm
