import torch
from torch import nn
from fork import crash, demos

torch.manual_seed(0)
paths = demos().flatten(1)                                       # 길 하나를 숫자 32개로 편다
net = nn.Sequential(nn.Linear(33, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 32))
opt = torch.optim.Adam(net.parameters(), 1e-3)
for _ in range(4000):
    clean = paths[torch.randint(400, (256,))]
    noise, t = torch.randn_like(clean), torch.rand(256, 1)       # t가 0이면 잡음뿐, 1이면 원래 길
    guess = net(torch.cat([noise * (1 - t) + clean * t, t], 1))
    loss = (guess - clean).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
torch.save(net, "fork.pt")

@torch.no_grad()
def draw(count, steps):
    now = torch.randn(count, 32)                                 # 아무렇게나 흩어진 점에서 출발
    for k in range(steps):
        guess = net(torch.cat([now, torch.full((count, 1), k / steps)], 1))
        now = now + (guess - now) / (steps - k)                  # 남은 걸음 수로 나눈 만큼만 다가간다
    return now.view(count, 16, 2)

for steps in [1, 2, 5, 10, 30]:
    made = draw(1000, steps)
    left = (made[:, 8, 0] < 0).float().mean()
    print(f"{steps:2d}걸음: 부딪힘 {crash(made).float().mean():.0%}, 왼쪽으로 간 비율 {left:.0%}")
#  1걸음: 부딪힘 100%, 왼쪽으로 간 비율 5%
#  2걸음: 부딪힘 29%, 왼쪽으로 간 비율 42%
#  5걸음: 부딪힘 3%, 왼쪽으로 간 비율 45%
# 10걸음: 부딪힘 0%, 왼쪽으로 간 비율 48%
# 30걸음: 부딪힘 0%, 왼쪽으로 간 비율 46%
