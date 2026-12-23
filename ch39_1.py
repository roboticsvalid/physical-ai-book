from judge import interval

def card(name, task, demos, wins, trials, settings, limits):
    low, high = interval(wins, trials)
    lines = [f"# {name}", "", f"- 하는 일: {task}", f"- 시범: {demos}", f"- 설정: {settings}",
             f"- 성공률: {wins / trials:.0%} ({trials}번 시험, 95% 범위 {low:.0%}~{high:.0%})",
             f"- 안 되는 것: {limits}"]
    return "\n".join(lines)

print(card("act_pick_sim", "빨간 블록을 집어 파란 원에 놓기", "시뮬레이션 SO-101, 60번",
           wins=45, trials=50, settings="카메라 2대(128×96), 1초에 20번, 40개 예측 20개 실행",
           limits="블록이 25cm보다 멀 때, 조명이 어두울 때"))
# # act_pick_sim
#
# - 하는 일: 빨간 블록을 집어 파란 원에 놓기
# - 시범: 시뮬레이션 SO-101, 60번
# - 설정: 카메라 2대(128×96), 1초에 20번, 40개 예측 20개 실행
# - 성공률: 90% (50번 시험, 95% 범위 79%~96%)
# - 안 되는 것: 블록이 25cm보다 멀 때, 조명이 어두울 때
