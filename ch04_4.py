import numpy as np
from arm import Arm
from expert import plan

arm = Arm()
for name, side in {"앞뒤": [1, 0], "옆": [0, 1]}.items():
    for miss in [0, 5, 10, 15]:
        wins = 0
        for seed in range(20):
            arm.reset(seed)
            real = arm.data.qpos[arm.block:arm.block + 2].copy()
            # 시범자에게 틀린 자리를 알려 주고
            arm.data.qpos[arm.block:arm.block + 2] += np.array(side) * miss / 1000
            path = plan(arm)
            arm.data.qpos[arm.block:arm.block + 2] = real    # 블록은 원래 자리로 되돌린다
            for action in path:
                arm.step(action)
            wins += arm.success()
        print(f"{name} {miss:2d}mm 빗나감: 성공 {wins}/20")
# 앞뒤  0mm 빗나감: 성공 20/20
# 앞뒤  5mm 빗나감: 성공 18/20
# 앞뒤 10mm 빗나감: 성공 1/20
# 앞뒤 15mm 빗나감: 성공 0/20
# 옆  0mm 빗나감: 성공 20/20
# 옆  5mm 빗나감: 성공 20/20
# 옆 10mm 빗나감: 성공 20/20
# 옆 15mm 빗나감: 성공 0/20
