def policy(angle, goal):
    """지금 각도와 목표를 보고 이번에 움직일 만큼을 정한다."""
    return 0.3 * (goal - angle)                  # 남은 거리의 30%만큼 간다

angle, goal = 0.0, 90.0
for tick in range(12):
    angle += policy(angle, goal)                 # 본다 → 정한다 → 움직인다
    if tick % 3 == 2:
        print(f"{tick + 1:2d}번째: {angle:5.1f}도")
#  3번째:  59.1도
#  6번째:  79.4도
#  9번째:  86.4도
# 12번째:  88.8도
