"""행동 복제: 숫자 관측을 보고 앞으로 할 명령 chunk개를 예측하는 작은 신경망."""
import numpy as np
import torch
from torch import nn

class Policy(nn.Module):
    def __init__(self, obs, act, eps, chunk=1, width=256, seed=0):
        super().__init__()
        torch.manual_seed(seed)   # 같은 seed면 같은 결과가 나온다
        last = np.searchsorted(eps, eps, side="right") - 1   # 그 순간이 속한 에피소드의 마지막 번호
        ahead = np.minimum(np.arange(len(obs))[:, None] + np.arange(chunk), last[:, None])
        self.x, self.y = torch.tensor(obs), torch.tensor(act[ahead])       # 답: 지금부터 chunk개의 명령
        self.register_buffer("mx", self.x.mean(0)); self.register_buffer("sx", self.x.std(0) + 1e-4)
        self.register_buffer("my", self.y.mean((0, 1)))
        self.register_buffer("sy", self.y.std((0, 1)) + 1e-4)
        self.chunk = chunk
        self.net = nn.Sequential(
            nn.Linear(obs.shape[1], width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, chunk * act.shape[1]),
        )

    def forward(self, x):
        return self.net((x - self.mx) / self.sx).view(len(x), self.chunk, -1)

    def fit(self, steps=4000, batch=256):
        opt = torch.optim.Adam(self.parameters(), 1e-3)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)      # 뒤로 갈수록 조금씩만 고친다
        for _ in range(steps):
            i = torch.randint(len(self.x), (batch,))
            loss = (self(self.x[i]) - (self.y[i] - self.my) / self.sy).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); plan.step()
        return loss.item()

    @torch.no_grad()
    def act(self, obs):
        """관측 하나를 받아 명령 (chunk, 6)개를 진짜 각도로 돌려준다."""
        return (self(torch.tensor(obs)[None])[0] * self.sy + self.my).numpy()
