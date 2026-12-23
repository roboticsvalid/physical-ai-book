import numpy as np
from arm import Arm
from expert import plan

arm = Arm()
arm.reset(seed=3)
commands, reached = plan(arm), []
for action in commands:
    arm.step(action)
    reached.append(arm.state())                              # 실제로 도달한 각도
for name, actions in {"명령": commands, "도달한 각도": reached}.items():
    arm.reset(seed=3)
    force = []
    for t, action in enumerate(actions):
        arm.step(action)
        if 40 <= t < 70:                                     # 블록을 들고 있는 동안
            force.append(abs(arm.data.actuator_force[5]))
    print(f"{name} 재생: 쥐는 힘 {np.mean(force):.2f}, 성공 {arm.success()}")
# 명령 재생: 쥐는 힘 2.94, 성공 True
# 도달한 각도 재생: 쥐는 힘 2.60, 성공 True
