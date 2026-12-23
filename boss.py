"""장면을 보고 다음 기술을 고르고, 끝날 때까지 맡긴다."""
import mujoco
from drawer import see
from skills import ended, inside

def next_skill(arm):
    if arm.done():
        return None                                              # 다 됐다
    if inside(arm):
        return "닫기"
    return "넣기" if arm.where()[1] > 0.055 else "열기"

def work(arm, skills, seed, trouble=None, handoff=True, limit=600):
    """기술을 이어 가며 일을 끝낸다. (성공, 쓴 기술 목록)을 돌려준다."""
    arm.reset(seed)
    now, since, used, t = None, 0, [], 0
    while t < limit and not (arm.done() and arm.tip()[2] > 0.05):
        ready = ended(arm, now) if now else True
        if handoff:   # 끝났고, 손을 든 뒤에만 넘긴다. 너무 오래 걸려도 다시 고른다
            ready = now is None or since > 14 or (ready and arm.tip()[2] > 0.062)
            # 시작 조건이 깨지면 바로 다시 고른다
            ready = ready or (now == "넣기" and arm.where()[1] < 0.05)
        if ready:
            pick, since = next_skill(arm), 0
            if pick:
                used.append(pick)
            now = pick
        since += 1
        chunk = skills[now].act(see(arm))[:10] if now else [arm.data.ctrl.copy()] * 10
        for action in chunk:
            arm.step(action)
            t += 1
            if trouble:
                trouble(arm, t)
    return arm.done(), used

def slam(arm, t):
    """5초에 누가 서랍을 닫아 버린다."""
    if t == 100:
        arm.data.qpos[arm.slide] = 0
        mujoco.mj_forward(arm.model, arm.data)

def steal(arm, t):
    """9.5초에 누가 서랍에서 블록을 꺼내 놓는다."""
    if t == 190:
        arm.data.qpos[arm.block:arm.block + 3] = [0.18, -0.12, 0.0125]
        mujoco.mj_forward(arm.model, arm.data)
