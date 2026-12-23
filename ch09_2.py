import torch
from rollout import score

policy = torch.load("bc_1.pt", weights_only=False)
print(f"성공률 {score(policy):.0%}")
# 성공률 16%
