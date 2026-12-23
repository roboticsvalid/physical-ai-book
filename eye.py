"""화면 두 장과 관절 각도를 보고 명령 묶음을 예측하는 작은 ACT."""
import numpy as np
import torch
from torch import nn
from bc import Policy

def shrink(a, b):
    # 가로세로를 절반으로
    return nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.ReLU())

class Eye(Policy):
    def __init__(self, images, obs, act, eps, chunk=20, dim=128, layers=2):
        super().__init__(obs, act, eps, chunk)
        self.images = torch.tensor(images)   # (순간, 카메라 2, 색 3, 세로, 가로)
        self.cnn = nn.Sequential(shrink(3, 32), shrink(32, 64), shrink(64, 96), shrink(96, dim))
        self.joint = nn.Linear(obs.shape[1], dim)   # 관절 각도도 한 조각으로 만든다
        self.place = nn.Parameter(torch.randn(1, 97, dim) * 0.02)   # 조각마다 붙는 자리 이름표
        self.ask = nn.Parameter(torch.randn(1, chunk, dim) * 0.02)   # 명령마다 하나씩 갖는 질문
        layer = nn.TransformerDecoderLayer(
            dim, 4, 4 * dim, dropout=0, batch_first=True, norm_first=True
        )
        self.look, self.net = nn.TransformerDecoder(layer, layers), nn.Linear(dim, act.shape[1])

    def parts(self, images, state):
        """화면과 관절 각도를 조각 97개로 바꾼다."""
        spots = self.cnn(images.flatten(0, 1).float() / 127.5 - 1)            # (n*2, 128, 6, 8)
        spots = spots.flatten(2).transpose(1, 2).reshape(len(images), 96, -1)
        joint = self.joint((state - self.mx) / self.sx)[:, None]
        return torch.cat([spots, joint], 1) + self.place

    def decide(self, parts):
        """질문마다 필요한 조각을 골라 보고 명령을 정한다."""
        return self.net(self.look(self.ask.expand(len(parts), -1, -1), parts))

    def forward(self, images, state):
        return self.decide(self.parts(images, state))

    def batch(self, i):
        return self.images[i], self.x[i]

    def fit(self, steps=2000, batch=64):
        opt = torch.optim.AdamW(self.parameters(), 1e-3)
        # 살살 시작해 살살 끝낸다
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.05)
        for step in range(1, steps + 1):
            i = torch.randint(len(self.x), (batch,))
            loss = (self(*self.batch(i)) - (self.y[i] - self.my) / self.sy).abs().mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)   # 한 번에 너무 크게 고치지 않는다
            opt.step(); plan.step()
            if step % 500 == 0:
                print(f"{step}번째 손실 {loss.item():.3f}", flush=True)

    def see(self, arm):
        """로봇을 움직일 때 볼 것: 화면 두 장과 관절 각도."""
        both = np.stack([arm.image("front"), arm.image("wrist_cam")]).transpose(0, 3, 1, 2)
        return torch.tensor(both), torch.tensor(arm.state(), dtype=torch.float32)

    @torch.no_grad()
    def act(self, seen):
        return (self(*[s[None] for s in seen])[0] * self.sy + self.my).numpy()
