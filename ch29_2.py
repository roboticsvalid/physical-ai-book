import numpy as np
from bc import Policy
from demos import observe
from duo import score

obs, act, eps = np.load("data/duo.npz").values()
rates = np.zeros((2, 2))
for seed in range(2):                                            # 운에 흔들리지 않게 두 번씩 가르친다
    whole = Policy(obs, act, eps, chunk=20, width=512, seed=seed)
    whole.fit(12000)
    rates[seed, 0] = score(lambda arm: whole.act(observe(arm)))
    parts = []
    for own in (slice(0, 6), slice(6, 12)):
        see = np.r_[own, 12:15]                                  # 자기 관절 6개와 블록 3개
        policy = Policy(obs[:, see], act[:, own], eps, chunk=20, width=512, seed=seed)
        policy.fit(12000)
        parts.append((see, policy))
    each = lambda arm: np.hstack([policy.act(observe(arm)[see]) for see, policy in parts])
    rates[seed, 1] = score(each)
print("머리 하나: {:.0%}, 팔마다 하나: {:.0%}".format(*rates.mean(axis=0)))
# 머리 하나: 85%, 팔마다 하나: 90%
