from arm import Arm
from brain import Brain
from rollout import run

arm = Arm()
for step in ["001000", "002000", "003000", "004000", "006000", "008000"]:
    policy = Brain(f"runs/act/checkpoints/{step}/pretrained_model")
    wins = sum(run(policy, seed, use=20, arm=arm) for seed in range(50))
    print(f"{int(step):,}번 고친 저장본: {wins / 50:.0%}")
# 1,000번 고친 저장본: 16%
# 2,000번 고친 저장본: 58%
# 3,000번 고친 저장본: 34%
# 4,000번 고친 저장본: 22%
# 6,000번 고친 저장본: 66%
# 8,000번 고친 저장본: 92%
