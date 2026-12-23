import numpy as np
from bc import Policy
from drawer import score

data = dict(np.load("data/drawer.npz"))

for demos in [10, 30, 140]:
    keep = data["eps"] < demos
    policy = Policy(*(d[keep] for d in data.values()), chunk=20)
    policy.fit(8000)
    print(f"시범 {demos}번: {score(policy):.0%}")
# 시범 10번: 60%
# 시범 30번: 98%
# 시범 140번: 100%
