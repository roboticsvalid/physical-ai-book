"""작은 세계 모델: 블록 자리와 미는 방법을 보고 블록이 얼마나 옮겨 갈지 예측한다."""
import torch
from torch import nn

class World(nn.Module):
    def __init__(self, asked, moved, width=256):
        super().__init__()
        self.x, self.y = torch.tensor(asked), torch.tensor(moved)
        self.register_buffer("mx", self.x.mean(0)); self.register_buffer("sx", self.x.std(0))
        self.register_buffer("sy", self.y.std(0))
        self.net = nn.Sequential(
            nn.Linear(self.x.shape[1], width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )

    def forward(self, asked):
        return self.net((asked - self.mx) / self.sx) * self.sy

    def fit(self, steps=5000):
        opt = torch.optim.AdamW(self.parameters(), 1e-3, weight_decay=1e-3)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            i = torch.randint(len(self.x), (256,))
            loss = ((self(self.x[i]) - self.y[i]) / self.sy).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); plan.step()
