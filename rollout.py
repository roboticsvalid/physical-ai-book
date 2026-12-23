"""정책에게 로봇을 맡기고 성공률을 잰다."""
from arm import Arm
from demos import observe

def run(policy, seed, use=1, ticks=140, arm=None, watch=None):
    """한 번 해 본다. 예측한 명령 묶음에서 앞의 use개만 실행하고 다시 예측한다."""
    arm = arm or Arm()
    arm.reset(seed)
    see, t = getattr(policy, "see", observe), 0   # 화면을 보는 정책(11장)은 보는 방법을 따로 갖는다
    while t < ticks:
        for action in policy.act(see(arm))[:use]:
            arm.step(action)
            t += 1
            if watch:
                watch(arm, t)                                # 화면을 남기거나 기록할 때 쓴다
    return arm.success()

def score(policy, use=1, episodes=50):
    arm = Arm()
    return sum(run(policy, seed, use, arm=arm) for seed in range(episodes)) / episodes
