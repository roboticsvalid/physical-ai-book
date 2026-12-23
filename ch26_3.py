import numpy as np
from arm import HOME, Arm
from bc import Policy
from demos import collect, observe
from expert import smooth

arm, rng, policy = Arm(), np.random.default_rng(0), Policy(*collect(50), chunk=20)
policy.fit()

def attempt(wrong):
    """블록의 자리를 wrong만큼 틀리게 보고 옮긴다. 든 순간에 빈손이면 바로 그만두고 False."""
    for t in range(0, 110, 10):
        seen = observe(arm)
        if t < 40:   # 쥔 뒤에는 블록이 집게 안에 있으니 제대로 보인다
            seen[6:8] += wrong
        for action in policy.act(seen)[:10]:
            arm.step(action)
        if t == 40 and arm.state()[5] < 0.05:                # 들어 올렸는데 집게가 끝까지 닫혀 있다
            return False
    return True

for tries in [1, 2, 3]:
    wins = 0
    for seed in range(100):
        arm.reset(seed)
        for _ in range(tries):
            if attempt(rng.normal(0, 0.007, 2)):
                break
            for action in smooth(arm.data.ctrl.copy(), HOME, 14):       # 처음 자세로 돌아가 다시 본다
                arm.step(action)
        wins += arm.success()
    print(f"최대 {tries}번 시도: {wins}%")
# 최대 1번 시도: 75%
# 최대 2번 시도: 80%
# 최대 3번 시도: 87%
