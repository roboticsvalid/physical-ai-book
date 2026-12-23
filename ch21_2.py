import numpy as np
from arm import Arm

arm, rng = Arm(), np.random.default_rng(0)
moved = lifted = wins = 0
for episode in range(1000):
    arm.reset(episode)
    start, target, top = arm.block_pos(), arm.data.ctrl.copy(), 0
    for _ in range(98):
        target = np.clip(target + rng.normal(0, 0.08, 6), *arm.model.actuator_ctrlrange.T)
        arm.step(target)
        top = max(top, arm.block_pos()[2])
    moved += np.linalg.norm(arm.block_pos()[:2] - start[:2]) > 0.01
    lifted += top > 0.03
    wins += arm.success()
print(f"아무렇게나 1,000번: 블록을 건드림 {moved}번, 들어 올림 {lifted}번, 성공 {wins}번")
# 아무렇게나 1,000번: 블록을 건드림 101번, 들어 올림 4번, 성공 0번
