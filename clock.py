"""함수를 여러 번 불러 걸린 시간을 잰다(ms)."""
import time
import numpy as np

def clock(work, times=60, skip=5):
    spent = []
    for _ in range(times + skip):
        start = time.perf_counter()
        work()
        spent.append((time.perf_counter() - start) * 1000)
    return f"가운데 {np.median(spent[skip:]):.1f}ms, 느릴 때 {np.quantile(spent[skip:], 0.95):.1f}ms"
