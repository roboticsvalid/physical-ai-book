import numpy as np

rng = np.random.default_rng(0)
for trials in [10, 30, 50, 100, 300]:
    rates = rng.binomial(trials, 0.8, 100_000) / trials
    low, high = np.percentile(rates, [2.5, 97.5])
    print(f"{trials:3d}번 시험: 스무 번 중 열아홉 번은 {low:.0%} ~ {high:.0%} 사이")
#  10번 시험: 스무 번 중 열아홉 번은 50% ~ 100% 사이
#  30번 시험: 스무 번 중 열아홉 번은 63% ~ 93% 사이
#  50번 시험: 스무 번 중 열아홉 번은 68% ~ 90% 사이
# 100번 시험: 스무 번 중 열아홉 번은 72% ~ 87% 사이
# 300번 시험: 스무 번 중 열아홉 번은 75% ~ 84% 사이
