import numpy as np
import torch
from seer import Seer

images, answers = np.load("data/judge.npz").values()
test = slice(1000, 1300)                                         # 뒤의 300장은 시험용
for count in [100, 300, 1000]:
    torch.manual_seed(0)
    seer = Seer().fit(images[:count], answers[:count])
    said = seer.sure(images[test]) > 0.5
    print(
        f"사진 {count}장: {np.mean(said == answers[test]):.0%} 맞힘, "
        f"실패를 성공이라 함 {np.sum(said & ~answers[test])}번, "
        f"성공을 실패라 함 {np.sum(~said & answers[test])}번"
    )
torch.save(seer, "seer.pt")
# 사진 100장: 88% 맞힘, 실패를 성공이라 함 0번, 성공을 실패라 함 35번
# 사진 300장: 95% 맞힘, 실패를 성공이라 함 6번, 성공을 실패라 함 10번
# 사진 1000장: 97% 맞힘, 실패를 성공이라 함 6번, 성공을 실패라 함 3번
