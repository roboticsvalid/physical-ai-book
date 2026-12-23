"""화면 한 장을 보고 성공인지 판정하는 신경망."""
import torch
from torch import nn
from eye import shrink

class Seer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            shrink(3, 16), shrink(16, 32), shrink(32, 32), shrink(32, 32), nn.Flatten(),
            nn.Linear(32 * 6 * 8, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, images):
        return self.net(torch.as_tensor(images).permute(0, 3, 1, 2).float() / 127.5 - 1)[:, 0]

    def fit(self, images, answers, steps=600):
        opt = torch.optim.AdamW(self.parameters(), 1e-3, weight_decay=1e-2)
        answers = torch.as_tensor(answers).float()
        for _ in range(steps):
            i = torch.randint(len(images), (64,))
            loss = nn.functional.binary_cross_entropy_with_logits(self(images[i]), answers[i])
            opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def sure(self, images):
        """성공이라고 믿는 정도(0~1)."""
        return torch.sigmoid(self(images)).numpy()
