import numpy as np

log = np.load("data/doubt.npz")
wins, doubts = log["wins"], log["doubts"]
for share in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    line = np.quantile(doubts, share)
    go = doubts <= line
    print(f"선 {line:.4f}: 스스로 하는 일 {go.mean():4.0%}, 그 가운데 성공 {wins[go].mean():.0%}")
# 선 0.0101: 스스로 하는 일  50%, 그 가운데 성공 100%
# 선 0.0116: 스스로 하는 일  60%, 그 가운데 성공 100%
# 선 0.0190: 스스로 하는 일  70%, 그 가운데 성공 97%
# 선 0.0249: 스스로 하는 일  80%, 그 가운데 성공 92%
# 선 0.0335: 스스로 하는 일  90%, 그 가운데 성공 82%
# 선 0.0479: 스스로 하는 일 100%, 그 가운데 성공 74%
