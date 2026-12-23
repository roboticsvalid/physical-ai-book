import numpy as np
from bc import Policy
from fix import pack
from judge import interval
from rollout import run
from arm import Arm

arm = Arm()
three, grown = (tuple(np.load(f"data/{n}.npz").values()) for n in ("three", "grown"))
for name, data in [("사람의 시범 3번", three)] + [
    (f"불린 시범 {n}번", tuple(d[grown[2] < n] for d in grown)) for n in (10, 30, 100)
]:
    policy = Policy(*data, chunk=20)
    policy.fit(6000)
    wins = sum(run(policy, seed, 20, ticks=260, arm=arm) for seed in range(100))
    print(f"{name}: {wins}% (진짜 실력은 {interval(wins, 100)[0]:.0%} ~ {interval(wins, 100)[1]:.0%})")
# 사람의 시범 3번: 15% (진짜 실력은 9% ~ 23%)
# 불린 시범 10번: 82% (진짜 실력은 73% ~ 88%)
# 불린 시범 30번: 89% (진짜 실력은 81% ~ 94%)
# 불린 시범 100번: 97% (진짜 실력은 92% ~ 99%)
