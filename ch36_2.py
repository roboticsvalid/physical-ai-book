import numpy as np
from think import choose
from twin import Twin, play

record = np.load("data/real.npy")

def build(guess):
    """후보 숫자 네 개를 성질로 바꾼다. 앞의 셋은 배수라서 지수로 바꿔 늘 0보다 크게 한다."""
    return Twin(*np.exp(guess[:3]), late=int(round(np.clip(guess[3] + 1.5, 0, 4))))

def cost(tries):
    return np.array([np.abs(play(build(guess)) - record).mean() for guess in tries])

best = choose(cost, size=4, count=40, turns=6)
power, drag, stick = np.exp(best[:3])
print(f"찾은 성질: 힘 {power:.2f}, 버팀 {drag:.2f}, 마찰 {stick:.2f}, 늦음 {build(best).late}칸")
left, noise = np.degrees([cost([best])[0], 0.003 * np.sqrt(2 / np.pi)])
print(f"남은 차이: {left:.2f}도(센서의 떨림만으로도 {noise:.2f}도)")
np.save("data/twin.npy", [power, drag, stick, build(best).late])
# 찾은 성질: 힘 0.37, 버팀 2.29, 마찰 0.78, 늦음 2칸
# 남은 차이: 0.15도(센서의 떨림만으로도 0.14도)
