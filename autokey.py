"""사람 대신 키를 차례로 눌러 블록을 옮긴다."""
from teleop import DOWN, ENTER, LEFT, PGDN, PGUP, RIGHT, UP, Teleop

def drive(arm):
    """블록 위 → 내려가기 → 쥐기 → 들기 → 원 위 → 내려가기 → 놓기를 키로 누른다."""
    hand, done = Teleop(arm), []
    def keys(key, n=1):
        for _ in range(n + 3):   # 마지막 셋은 팔이 따라올 때까지 기다린다
            if n > 0:
                hand.press(key)
                n -= 1
            for _ in range(3):
                done.append(hand.action(arm))
                arm.step(done[-1])
    def go(x, y):
        dx, dy = round((x - hand.want[0]) * 100), round((y - hand.want[1]) * 100)
        keys(UP if dx > 0 else DOWN, abs(dx))
        keys(LEFT if dy > 0 else RIGHT, abs(dy))
    go(*arm.block_pos()[:2]); keys(PGDN, 5); keys(ENTER); keys(PGUP, 5)
    go(*arm.goal[:2]); keys(PGDN, 4); keys(ENTER)
    return done
