"""말로 시키는 서랍 정리 로봇."""
import re
from drawer import see
from guard import Guard
from skills import ended, inside

WORDS = {"정리": ["치워", "정리", "넣어", "담아"], "열기": ["열어", "열"], "닫기": ["닫아", "닫"]}

def goal_of(text):
    """말에서 목표를 뽑는다. '멈춤', 목표, 또는 모르겠으면 None."""
    text = re.sub(r"[^가-힣 ]", "", text)
    if any(word in text for word in ("멈춰", "그만", "정지", "잠깐")):
        return "멈춤"
    if re.search(r"지\s?(마|말)", text):
        return None
    found = [goal for goal, words in WORDS.items() if any(word in text for word in words)]
    return found[0] if len(found) == 1 else None

class Helper:
    def __init__(self, arm, skills, talk=print):
        self.arm, self.skills, self.guard, self.talk = arm, skills, Guard(arm), talk
        self.goal, self.now, self.since, self.tries, self.t = None, None, 0, {}, 0

    def say(self, text):
        self.talk(f"  {self.t / 20:4.1f}초  {text}")

    def hear(self, text):
        goal = goal_of(text)
        self.say(f"들음 '{text}' → {goal or '되묻기: 정리할까요, 열까요, 닫을까요?'}")
        if goal:
            self.goal, self.now, self.tries = None if goal == "멈춤" else goal, None, {}

    def reached(self):
        return self.arm.done() if self.goal == "정리" else ended(self.arm, self.goal)

    def choose(self):
        """목표와 장면을 보고 다음 기술을 고른다. 같은 기술을 네 번째 고르면 도움을 청한다."""
        if self.goal in ("열기", "닫기"):
            pick = self.goal
        else:
            pick = "닫기" if inside(self.arm) else "넣기" if self.arm.where()[1] > 0.055 else "열기"
        self.tries[pick] = self.tries.get(pick, 0) + 1
        if self.tries[pick] > 3:
            self.say(f"도움 요청: '{pick}'이(가) 세 번 해도 안 됩니다")
            self.goal = None
            return None
        self.say(f"기술 시작: {pick} ({self.tries[pick]}번째)")
        return pick

    def tick(self):
        """0.5초어치를 움직인다."""
        arm = self.arm
        raised = arm.tip()[2] > 0.055
        if self.goal and self.reached() and raised:
            self.say(f"끝: {self.goal}")
            self.goal = self.now = None
        if self.goal:
            broken = self.now == "넣기" and arm.where()[1] < 0.05
            if (
                self.now is None
                or self.since > 14
                or broken
                or (ended(arm, self.now) and arm.tip()[2] > 0.062)
            ):
                self.now, self.since = self.choose(), 0
        self.since += 1
        chunk = (
            self.skills[self.now].act(see(arm))[:10]
            if self.goal and self.now
            else [arm.data.ctrl.copy()] * 10
        )
        for action in chunk:
            arm.step(self.guard.check(arm, action))
            self.t += 1
