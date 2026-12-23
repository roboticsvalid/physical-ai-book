import numpy as np
from arm import Arm
from film import film
from vary import Vary

arm, rng = Arm(), np.random.default_rng(0)
vary = Vary(arm)
data = film(arm, range(1000, 1120), before_shot=lambda: vary.shuffle(rng))
np.savez("data/varied.npz", *data)
print("모은 순간:", len(data[0]), "화면 크기:", data[0].shape[1:])
# 모은 순간: 11760 화면 크기: (2, 3, 96, 128)
