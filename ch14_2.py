from judge import interval

for wins, trials in [(9, 10), (45, 50), (270, 300), (10, 10), (50, 50)]:
    low, high = interval(wins, trials)
    print(f"{trials}번 중 {wins}번 성공 → 진짜 실력은 {low:.0%} ~ {high:.0%}")
# 10번 중 9번 성공 → 진짜 실력은 60% ~ 98%
# 50번 중 45번 성공 → 진짜 실력은 79% ~ 96%
# 300번 중 270번 성공 → 진짜 실력은 86% ~ 93%
# 10번 중 10번 성공 → 진짜 실력은 72% ~ 100%
# 50번 중 50번 성공 → 진짜 실력은 93% ~ 100%
