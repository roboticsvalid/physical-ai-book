import numpy as np
from arm import Arm
from expert import plan

np.set_printoptions(precision=2, suppress=True)
arm = Arm()
arm.reset(seed=3)
print("시각   지금 각도(관측)                       내린 명령(행동)")
for t, action in enumerate(plan(arm)):
    if t in (0, 10, 20, 30, 34):
        print(f"{t / 20:.2f}초 {arm.state()}  {action}")     # 관측을 먼저 적고
    arm.step(action)                                         # 그다음 움직인다
# 시각   지금 각도(관측)                       내린 명령(행동)
# 0.00초 [ 0.  -1.2  1.2  1.   0.   0.3]  [-0.   -1.19  1.19  1.01 -0.    0.3 ]
# 0.50초 [-0.22 -0.72  0.79  1.33 -0.03  0.59]  [-0.26 -0.68  0.76  1.36 -0.03  0.61]
# 1.00초 [-0.33 -0.49  0.69  1.36 -0.04  0.7 ]  [-0.33 -0.47  0.73  1.32 -0.04  0.7 ]
# 1.50초 [-0.33 -0.4   0.9   1.07 -0.04  0.59]  [-0.33 -0.4   0.9   1.07 -0.04  0.46]
# 1.70초 [-0.33 -0.4   0.9   1.07 -0.04  0.08]  [-0.33 -0.4   0.9   1.07 -0.04 -0.02]
