import mujoco
import numpy as np
from arm import Arm
from expert import plan

arm, held, empty = Arm(), [], []
for seed in range(40):
    arm.reset(seed)
    path = plan(arm)
    if seed % 2:   # 절반은 블록을 몰래 옆으로 옮겨 빈손이 되게 한다
        arm.data.qpos[arm.block + 1] += 0.05
        mujoco.mj_forward(arm.model, arm.data)
    for action in path[:46]:                                     # 쥐고 들어 올린 순간까지만
        arm.step(action)
    (empty if seed % 2 else held).append((abs(arm.data.actuator_force[5]), arm.state()[5]))
for name, seen in [("쥐고 있을 때", held), ("빈손일 때  ", empty)]:
    force, angle = np.mean(seen, axis=0)
    print(f"{name}: 집게 힘 {force:.2f}, 집게 각도 {angle:+.2f}라디안")
# 쥐고 있을 때: 집게 힘 2.94, 집게 각도 +0.09라디안
# 빈손일 때  : 집게 힘 0.00, 집게 각도 -0.05라디안
