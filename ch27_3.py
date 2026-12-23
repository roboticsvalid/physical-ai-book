import numpy as np
from bc import Policy
from drawer import score, see

data = dict(np.load("data/drawer.npz"))
for name, hide in [
    ("다 보인다", []),
    ("서랍이 열린 길이를 가림", [10]),
    ("블록의 자리를 가림", [6, 7, 8]),
    ("둘 다 가림", [6, 7, 8, 10]),
]:
    obs = data["obs"].copy()
    obs[:, hide] = 0
    def look(arm):
        seen = see(arm)
        seen[hide] = 0
        return seen
    policy = Policy(obs, data["act"], data["eps"], chunk=20)
    policy.fit(8000)
    print(f"{name}: {score(policy, look):.0%}")
# 다 보인다: 100%
# 서랍이 열린 길이를 가림: 84%
# 블록의 자리를 가림: 12%
# 둘 다 가림: 2%
