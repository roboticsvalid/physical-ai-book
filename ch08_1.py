import numpy as np
from arm import Arm
from autokey import drive

arm = Arm()
for seed in range(4):
    arm.reset(seed)
    done = drive(arm)
    first = arm.block_pos()
    arm.reset(seed)
    for action in done:                                           # 저장한 명령을 되감아 돌린다
        arm.step(action)
    print(
        f"{seed}번: {len(done) / 20:.0f}초, 성공 {arm.success()}, "
        f"되감은 결과와 차이 {np.abs(arm.block_pos() - first).max() * 1000:.3f}mm"
    )
# 0번: 10초, 성공 True, 되감은 결과와 차이 0.000mm
# 1번: 12초, 성공 True, 되감은 결과와 차이 0.000mm
# 2번: 10초, 성공 True, 되감은 결과와 차이 0.000mm
# 3번: 11초, 성공 True, 되감은 결과와 차이 0.000mm
