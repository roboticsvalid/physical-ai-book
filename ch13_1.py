import torch
from torch import nn
from fork import crash, demos

torch.manual_seed(0)
paths = demos()
net = nn.Sequential(nn.Linear(1, 128), nn.ReLU(), nn.Linear(128, 32))
opt = torch.optim.Adam(net.parameters(), 1e-3)
for _ in range(1500):
    pick = paths[torch.randint(400, (64,))]
    loss = (net(torch.zeros(64, 1)).view(64, 16, 2) - pick).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

answer = net(torch.zeros(1, 1)).view(1, 16, 2).detach()
print("가운데 지점의 좌우 위치:", round(answer[0, 8, 0].item(), 2))
print("기둥에 부딪히는가:", bool(crash(answer)))
print("시범 가운데 부딪힌 것:", int(crash(paths).sum()), "개")
# 가운데 지점의 좌우 위치: 0.07
# 기둥에 부딪히는가: True
# 시범 가운데 부딪힌 것: 0 개
