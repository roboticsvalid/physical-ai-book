import numpy as np
from stack import collect

data, tried = collect(300)
np.savez("data/stack.npz", *data)
print(f"{tried}번 해서 300번 성공, 선생님의 성공률 {300 / tried:.0%}")
# 400번 해서 300번 성공, 선생님의 성공률 75%
