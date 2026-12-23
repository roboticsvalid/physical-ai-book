import numpy as np
import torch
from seer import Seer

images, answers = np.load("data/judge.npz").values()
seer = torch.load("seer.pt", weights_only=False)
sure, truth = seer.sure(images[1000:]), answers[1000:]
for line in [0.1, 0.5, 0.9, 0.99]:
    said = sure > line
    print(
        f"선 {line}: 성공이라 한 것 {said.sum()}번 중 진짜 {truth[said].mean():.1%}, "
        f"놓친 성공 {np.sum(~said & truth)}번"
    )
# 선 0.1: 성공이라 한 것 151번 중 진짜 96.0%, 놓친 성공 3번
# 선 0.5: 성공이라 한 것 151번 중 진짜 96.0%, 놓친 성공 3번
# 선 0.9: 성공이라 한 것 147번 중 진짜 96.6%, 놓친 성공 6번
# 선 0.99: 성공이라 한 것 140번 중 진짜 98.6%, 놓친 성공 10번
