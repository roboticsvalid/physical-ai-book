import numpy as np
import torch
from world import World

data = np.load("data/push.npz")
asked, moved = data["asked"], data["moved"]
torch.manual_seed(0)
for count in [300, 1000, 3700]:
    world = World(asked[300:300 + count], moved[300:300 + count])      # 앞의 300개는 시험용으로 남긴다
    world.fit()
    with torch.no_grad():
        miss = np.linalg.norm(world(torch.tensor(asked[:300])).numpy() - moved[:300], axis=1) * 1000
    print(
        f"{count}번 밀어 보고 배움: 빗나간 거리 가운데 값 {np.median(miss):.0f}mm, "
        f"심한 10%는 {np.quantile(miss, 0.9):.0f}mm 넘게"
    )
torch.save(world, "world.pt")
# 300번 밀어 보고 배움: 빗나간 거리 가운데 값 42mm, 심한 10%는 93mm 넘게
# 1000번 밀어 보고 배움: 빗나간 거리 가운데 값 25mm, 심한 10%는 69mm 넘게
# 3700번 밀어 보고 배움: 빗나간 거리 가운데 값 20mm, 심한 10%는 67mm 넘게
