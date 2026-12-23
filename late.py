"""답이 delay개 명령만큼 늦게 오는 정책을 세 가지 방법으로 돌린다."""
from demos import observe

def drive(arm, policy, seed, delay, way, use=10, ticks=200):
    """처음으로 성공한 때(초)를 돌려준다. 끝까지 못 하면 None."""
    arm.reset(seed)
    chunk, t, done = policy.act(observe(arm)), 0, None
    def go(actions):
        nonlocal t, done
        for action in actions:
            arm.step(action)
            t += 1
            done = t / 20 if done is None and arm.success() and arm.tip()[2] > 0.04 else done
    while t < ticks:
        first = use if way == "멈춤" else max(use - delay, 0)
        go(chunk[:first])
        seen = observe(arm)                                      # 화면을 찍고 답을 부탁한다
        if way == "멈춤":
            go([arm.data.ctrl.copy()] * delay)                   # 답이 올 때까지 제자리
        else:
            go(chunk[first:first + delay])                       # 답이 올 때까지 옛 묶음을 이어 간다
        chunk = policy.act(seen)[delay if way == "건너뜀" else 0:]
    return done if arm.success() else None
