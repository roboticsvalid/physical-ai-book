import torch
from rollout import score

policy = torch.load("eye.pt", weights_only=False)
see = policy.see
def without(cam):
    def look(arm):
        images, state = see(arm)
        images[cam] = 128                                        # 이 카메라는 회색만 보인다
        return images, state
    return look

for name, how in [("둘 다", see), ("앞 카메라 끔", without(0)), ("손목 카메라 끔", without(1))]:
    policy.see = how
    print(f"{name}: 성공률 {score(policy, use=10, episodes=20):.0%}")
# 둘 다: 성공률 65%
# 앞 카메라 끔: 성공률 0%
# 손목 카메라 끔: 성공률 0%
