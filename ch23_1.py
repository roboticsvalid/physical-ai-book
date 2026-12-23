from arm import Arm
from push import left, push

arm = Arm()
for seed in range(5):
    arm.reset(seed)
    before = left(arm)
    push(arm, (0, 0, 0))
    print(
        f"{seed}번: {before * 100:.0f}cm 앞에서 곧장 밀기 → {left(arm) * 100:.1f}cm 남음, "
        f"성공 {arm.success()}"
    )
# 0번: 18cm 앞에서 곧장 밀기 → 5.7cm 남음, 성공 False
# 1번: 25cm 앞에서 곧장 밀기 → 7.3cm 남음, 성공 False
# 2번: 19cm 앞에서 곧장 밀기 → 9.1cm 남음, 성공 False
# 3번: 18cm 앞에서 곧장 밀기 → 5.0cm 남음, 성공 False
# 4번: 21cm 앞에서 곧장 밀기 → 16.7cm 남음, 성공 False
