import numpy as np
from arm import Arm
from demos import collect, observe
from fix import join, pack, train
from rollout import run

arm, rng = Arm(), np.random.default_rng(0)
rate = lambda policy: np.mean([run(policy, seed, 10, arm=arm) for seed in range(100)])

def attempt(policy, seed, number, wobble=0.03):
    """흔들림을 섞어 한 번 해 보고, 성공하면 그 기록을 돌려준다."""
    arm.reset(seed)
    rows = []
    for t in range(0, 120, 10):
        if t % 20 == 0:                                          # 1초마다 다른 쪽으로 흔든다
            shift = np.append(rng.normal(0, wobble, 5), 0) * (t < 40)       # 집은 뒤에는 흔들지 않는다
        for action in policy.act(observe(arm))[:10] + shift:
            rows.append((observe(arm), action, number))
            arm.step(action)
    return rows if arm.success() else []

data = collect(10)
policy = train(data)
print(f"사람의 시범 10번: {rate(policy):.0%}")
for turn in range(1, 6):
    rows, count = [], 0
    for seed in range(150):
        new = attempt(policy, 10000 * turn + seed, count)
        rows, count = rows + new, count + bool(new)
    data = join(data, pack(rows))
    policy = train(data, steps=6000)
    print(f"{turn}번째: 150번 해 보고 {count}번 성공 → 다시 배운 뒤 {rate(policy):.0%}")
# 사람의 시범 10번: 62%
# 1번째: 150번 해 보고 41번 성공 → 다시 배운 뒤 72%
# 2번째: 150번 해 보고 52번 성공 → 다시 배운 뒤 89%
# 3번째: 150번 해 보고 63번 성공 → 다시 배운 뒤 94%
# 4번째: 150번 해 보고 51번 성공 → 다시 배운 뒤 97%
# 5번째: 150번 해 보고 61번 성공 → 다시 배운 뒤 97%
