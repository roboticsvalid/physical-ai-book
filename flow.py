"""흐름 맞추기 정책: 흩어진 숫자에서 시작해 명령 묶음을 다듬어 만든다."""
import torch
from torch import nn
from bc import Policy

class Flow(Policy):
    def __init__(self, obs, act, eps, chunk=20, width=512, seed=0, steps=10):
        super().__init__(obs, act, eps, chunk, width, seed)
        self.steps, size = steps, chunk * act.shape[1]
        self.net = nn.Sequential(
            nn.Linear(obs.shape[1] + size + 16, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, size),
        )

    def guess(self, x, mixed, t):
        """관측과 망가진 명령을 보고 원래 명령을 맞힌다."""
        wave = t * 2 ** torch.arange(8) * torch.pi / 2
        inputs = [(x - self.mx) / self.sx, mixed.flatten(1), wave.sin(), wave.cos()]
        return self.net(torch.cat(inputs, 1)).view(mixed.shape)

    def fit(self, steps=6000, batch=256):
        opt = torch.optim.Adam(self.parameters(), 1e-3)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            i = torch.randint(len(self.x), (batch,))
            clean = (self.y[i] - self.my) / self.sy
            noise, t = torch.randn_like(clean), torch.rand(batch, 1)
            mixed = noise * (1 - t[..., None]) + clean * t[..., None]
            loss = (self.guess(self.x[i], mixed, t) - clean).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); plan.step()
        return loss.item()

    @torch.no_grad()
    def act(self, obs):
        x, now = torch.tensor(obs)[None], torch.randn(1, self.chunk, self.y.shape[2])
        for k in range(self.steps):
            now = now + (self.guess(x, now, torch.full((1, 1), k / self.steps)) - now) / (
                self.steps - k
            )
        return (now[0] * self.sy + self.my).numpy()
