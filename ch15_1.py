import torch
from strange import strange

print("한 가지 모습으로만 배운 정책(11장)")
strange(torch.load("eye.pt", weights_only=False))
# 한 가지 모습으로만 배운 정책(11장)
#   처음 모습: 65%
#   조명만: 25%
#   색만: 0%
#   카메라만: 40%
#   모두: 0%
