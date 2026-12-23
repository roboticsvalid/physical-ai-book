import numpy as np
from arm import Arm
from spot import find

arm, miss = Arm(), []
for seed in range(50):
    arm.reset(seed)
    miss.append(np.linalg.norm(find(arm) - arm.block_pos()[:2]) * 1000)
print(f"찾은 자리와 진짜 자리의 차이: 평균 {np.mean(miss):.2f}mm, 가장 클 때 {np.max(miss):.2f}mm")
# 찾은 자리와 진짜 자리의 차이: 평균 0.24mm, 가장 클 때 0.90mm
