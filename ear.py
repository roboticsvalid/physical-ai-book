"""물건 목록, 관절 각도, 문장을 받아 명령 묶음을 예측하는 정책."""
import numpy as np
import torch
from torch import nn
from bc import Policy
from two import COLORS

SAY = [
    "{} 블록을 원에 놓아", "{} 블록 옮겨 줘", "{} 것을 집어", "저기 {} 블록 원에 옮겨",
    "{} 것 좀 놓아 줘",
]
WORDS = sorted({w for say in SAY for color in COLORS for w in say.format(color).split()})

def read(sentence, length=8):
    """문장을 단어 번호로 바꾼다. 처음 듣는 말과 빈자리는 0이다."""
    ids = [WORDS.index(w) + 1 if w in WORDS else 0 for w in sentence.split()][:length]
    return ids + [0] * (length - len(ids))

class Ear(Policy):
    def __init__(self, things, obs, act, eps, colors, chunk=20, dim=32):
        super().__init__(obs, act, eps, chunk)
        self.things, self.eps, self.sentence = torch.tensor(things), eps, ""
        # 에피소드마다 다섯 가지 말
        self.says = torch.tensor([[read(say.format(color)) for say in SAY] for color in colors])
        self.book = nn.Embedding(len(WORDS) + 1, dim, padding_idx=0)         # 단어마다 숫자 32개
        # 물건의 색을 단어와 견줄 수 있게 바꾼다
        self.color = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, dim))
        self.net = nn.Sequential(
            nn.Linear(obs.shape[1] + 3, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, chunk * act.shape[1]),
        )

    def choose(self, things, words):
        """말과 물건마다 얼마나 어울리는지(합이 1) 매긴다."""
        want, have = self.book(words).sum(1), self.color(things[..., 3:])
        return torch.softmax((want[:, None] * have).sum(-1), dim=1)

    def forward(self, things, state, words):
        spot = (self.choose(things, words)[..., None] * things[..., :3]).sum(1) * 10  # 고른 물건의 자리
        return self.net(torch.cat([(state - self.mx) / self.sx, spot], 1)).view(
            len(state), self.chunk, -1
        )

    def fit(self, steps=6000, batch=256):
        opt = torch.optim.AdamW(self.parameters(), 1e-3)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.05)
        for _ in range(steps):
            i = torch.randint(len(self.x), (batch,))
            # 그때그때 다른 말로 시킨 것으로 친다
            words = self.says[self.eps[i.numpy()], torch.randint(len(SAY), (batch,))]
            loss = (
                (self(self.things[i], self.x[i], words) - (self.y[i] - self.my) / self.sy).abs().mean()
            )
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step(); plan.step()
        return loss.item()

    def see(self, arm):
        return (
            torch.tensor(arm.things()),
            torch.tensor(arm.state(), dtype=torch.float32),
            torch.tensor(read(self.sentence)),
        )

    @torch.no_grad()
    def act(self, seen):
        return (self(*(s[None] for s in seen))[0] * self.sy + self.my).numpy()
