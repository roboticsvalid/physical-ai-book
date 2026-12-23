import time
from demos import collect

start = time.time()
obs, act, eps = collect(50)
print("관측", obs.shape, "행동", act.shape, "에피소드", eps.max() + 1, "번")
print("행동의 평균", act.mean(0).round(2))
print("행동의 폭  ", act.std(0).round(2))
print("걸린 시간이 1분 안쪽:", time.time() - start < 60)
# 관측 (4900, 9) 행동 (4900, 6) 에피소드 50 번
# 행동의 평균 [ 0.01 -0.18  0.39  1.27  0.06  0.31]
# 행동의 폭   [0.46 0.42 0.38 0.16 0.49 0.34]
# 걸린 시간이 1분 안쪽: True
