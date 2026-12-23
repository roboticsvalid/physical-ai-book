import numpy as np
from arm import Arm
from twin import Twin, play

rng = np.random.default_rng(0)
real = Twin(power=0.45, drag=2.2, stick=3.0, late=2)   # 실물 역할. 이 숫자는 모르는 것으로 친다
record = play(real) + rng.normal(0, 0.003, (120, 6))              # 각도 센서의 떨림(0.2도쯤)도 넣는다
np.save("data/real.npy", record)
gap = np.degrees(np.abs(play(Arm()) - record)).mean(axis=0)
print("관절마다 벌어진 각도(도):", gap.round(1))
# 관절마다 벌어진 각도(도): [ 5.2  3.4  3.8  5.2 12.3  1.6]
