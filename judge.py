"""성공 횟수에서 진짜 성공률이 있을 만한 범위를 구한다(윌슨 구간, 95%)."""
import numpy as np

def interval(wins, trials, z=1.96):
    rate, room = wins / trials, z * z / trials
    middle = (rate + room / 2) / (1 + room)
    half = z * np.sqrt(rate * (1 - rate) / trials + room / trials / 4) / (1 + room)
    return middle - half, middle + half
