import numpy as np
import torch
from eye import Eye
from strange import strange

policy = Eye(*np.load("data/varied.npz").values())
policy.fit(8000)
policy.images = policy.x = policy.y = None
torch.save(policy, "eye_varied.pt")
print("여러 모습으로 배운 정책")
strange(policy)
# 500번째 손실 0.100
# 1000번째 손실 0.066
# 1500번째 손실 0.078
# 2000번째 손실 0.046
# 2500번째 손실 0.044
# 3000번째 손실 0.035
# 3500번째 손실 0.035
# 4000번째 손실 0.033
# 4500번째 손실 0.033
# 5000번째 손실 0.024
# 5500번째 손실 0.023
# 6000번째 손실 0.015
# 6500번째 손실 0.015
# 7000번째 손실 0.012
# 7500번째 손실 0.013
# 8000번째 손실 0.010
# 여러 모습으로 배운 정책
#   처음 모습: 95%
#   조명만: 90%
#   색만: 95%
#   카메라만: 75%
#   모두: 75%
