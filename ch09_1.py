import torch
from bc import Policy
from demos import collect

obs, act, eps = collect(50)
policy = Policy(obs, act, eps)
print("고칠 숫자:", sum(p.numel() for p in policy.parameters()), "개")
print("마지막 손실:", round(policy.fit(), 3))
print("선생님:", act[30].round(2))
print("신경망:", policy.act(obs[30])[0].round(2))
torch.save(policy, "bc_1.pt")
# 고칠 숫자: 69894 개
# 마지막 손실: 0.01
# 선생님: [-0.5   0.02  0.46  1.09 -0.47  0.46]
# 신경망: [-0.5   0.02  0.46  1.09 -0.47  0.47]
