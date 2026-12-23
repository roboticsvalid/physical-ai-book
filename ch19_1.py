import numpy as np
from arm import Arm
from bc import Policy
from demos import collect
from late import drive

arm, policy = Arm(), Policy(*collect(50), chunk=40)
policy.fit(6000)
for delay in [0, 2, 4, 8, 12]:
    line = []
    for way in ["멈춤", "이어 쓰기", "건너뜀"]:
        done = [drive(arm, policy, seed, delay, way) for seed in range(50)]
        good = [d for d in done if d]
        line.append(f"{way} {len(good) * 2:3d}%" + (f"({np.mean(good):.1f}초)" if good else "       "))
    print(f"답이 {delay * 50:3d}ms 늦을 때: " + ", ".join(line))
# 답이   0ms 늦을 때: 멈춤 100%(4.4초), 이어 쓰기 100%(4.4초), 건너뜀 100%(4.4초)
# 답이 100ms 늦을 때: 멈춤 100%(5.2초), 이어 쓰기 100%(5.3초), 건너뜀 100%(4.4초)
# 답이 200ms 늦을 때: 멈춤 100%(6.0초), 이어 쓰기 100%(6.9초), 건너뜀 100%(4.4초)
# 답이 400ms 늦을 때: 멈춤 100%(7.7초), 이어 쓰기   0%       , 건너뜀 100%(4.4초)
# 답이 600ms 늦을 때: 멈춤 100%(9.3초), 이어 쓰기  78%(8.3초), 건너뜀  98%(4.4초)
