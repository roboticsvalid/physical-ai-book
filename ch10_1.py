import torch
from bc import Policy
from demos import collect
from rollout import score

policy = Policy(*collect(50), chunk=20)
print("출력 모양:", tuple(policy.act(policy.x[0].numpy()).shape))
print("마지막 손실:", round(policy.fit(), 3))
print(f"성공률 {score(policy, use=10):.0%}")
torch.save(policy, "bc_20.pt")
# 출력 모양: (20, 6)
# 마지막 손실: 0.023
# 성공률 100%
