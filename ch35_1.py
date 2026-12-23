import numpy as np
from arm import HOME, Arm
from guard import Guard

arm = Arm()
arm.reset(0)
guard = Guard(arm)
for name, action in [
    ("보통 명령", HOME + 0.05),
    ("튀는 명령", HOME + [1.5, 0, 0, 0, 0, 0]),
    ("깨진 숫자", HOME * np.nan),
]:
    safe = guard.check(arm, action)
    print(f"{name}: 어깨 {action[0]:+.2f} → {safe[0]:+.2f}, 지금까지 막은 횟수 {guard.count}")
# 보통 명령: 어깨 +0.05 → +0.05, 지금까지 막은 횟수 0
# 튀는 명령: 어깨 +1.50 → +0.25, 지금까지 막은 횟수 1
# 깨진 숫자: 어깨 +nan → +0.00, 지금까지 막은 횟수 2
