import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from eye import Eye
from rollout import score

data = LeRobotDataset("local/pick_block", root="data/pick_block")
images, state, action, episode = [], [], [], []
for item in (data[i] for i in range(len(data))):
    both = torch.stack([item["observation.images.front"], item["observation.images.wrist"]])
    images.append((both * 255).round().byte().numpy())           # 0~1을 0~255로 되돌려 메모리를 아낀다
    state.append(item["observation.state"].numpy())
    action.append(item["action"].numpy())
    episode.append(int(item["episode_index"]))

policy = Eye(*map(np.array, (images, state, action, episode)))
print("고칠 숫자:", sum(p.numel() for p in policy.parameters()), "개")
policy.fit()
policy.images = policy.x = policy.y = None                       # 다 쓴 자료는 빼고 저장한다
torch.save(policy, "eye.pt")
print(f"성공률 {score(policy, use=10):.0%}")
# 고칠 숫자: 731942 개
# 500번째 손실 0.057
# 1000번째 손실 0.036
# 1500번째 손실 0.018
# 2000번째 손실 0.010
# 성공률 72%
