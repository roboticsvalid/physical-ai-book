import time
import numpy as np
from arm import Arm
from push import left, push
from think import choose, imagine

arm, straight, planned, start = Arm(), [], [], time.time()
for seed in range(20):
    arm.reset(seed)
    push(arm, (0, 0, 0))
    straight.append(left(arm))
    arm.reset(seed)
    push(arm, choose(imagine(arm)))
    planned.append(left(arm))
print(
    f"곧장 밀기: 남은 거리 {np.median(straight) * 100:.1f}cm, "
    f"원 안 {np.mean(np.array(straight) < 0.045):.0%}"
)
print(
    f"계획 세우기: 남은 거리 {np.median(planned) * 100:.1f}cm, "
    f"원 안 {np.mean(np.array(planned) < 0.045):.0%}"
)
print(f"한 번 계획하는 데 {(time.time() - start) / 20:.0f}초(상상 {48 * 4}번)")
# 곧장 밀기: 남은 거리 7.5cm, 원 안 20%
# 계획 세우기: 남은 거리 0.7cm, 원 안 95%
# 한 번 계획하는 데 6초(상상 192번)
