import numpy as np
from arm import Arm
from demos import collect
from fix import join, pack, show, train
from rollout import run

arm, base = Arm(), collect(10)
rate = lambda policy: np.mean([run(policy, seed, 10, arm=arm) for seed in range(100)])

for seed in range(3):
    policy = train(base, seed=seed)
    # 시험에 안 쓰는 seed에서 실패를 찾는다
    fails = [s for s in range(3000, 3060) if not run(policy, s, 10, arm=arm)][:5]
    rows = []
    for number, s in enumerate(fails):
        arm.reset(s)
        show(arm, rows, number)
    aimed = train(join(base, pack(rows)), seed=seed)
    random = train(join(base, collect(5, first_seed=1010 + 5 * seed)), seed=seed)
    print(
        f"처음 {rate(policy):.0%} → 아무 자리 5번 더 {rate(random):.0%}, "
        f"실패한 자리 5번 더 {rate(aimed):.0%}"
    )
# 처음 62% → 아무 자리 5번 더 69%, 실패한 자리 5번 더 98%
# 처음 68% → 아무 자리 5번 더 94%, 실패한 자리 5번 더 97%
# 처음 65% → 아무 자리 5번 더 77%, 실패한 자리 5번 더 100%
