import json

SKILLS = {"열기", "넣기", "닫기"}

def accept(answer, scene):
    """언어 모델의 답을 확인한다. 쓸 수 없으면 까닭을 돌려준다."""
    try:
        skill = json.loads(answer)["skill"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None, "형식이 다르다"
    if skill not in SKILLS:
        return None, f"모르는 기술: {skill}"
    if skill == "넣기" and not scene["서랍 열림"]:
        return None, "서랍이 닫혀 있어 넣을 수 없다"
    return skill, "실행"

scene = {"서랍 열림": False, "블록 안에 있음": False}
for answer in [
    '{"skill": "열기"}', '{"skill": "넣기"}', '{"skill": "창문 닦기"}', "서랍을 열겠습니다!",
]:
    print(f"{answer} → {accept(answer, scene)}")
# {"skill": "열기"} → ('열기', '실행')
# {"skill": "넣기"} → (None, '서랍이 닫혀 있어 넣을 수 없다')
# {"skill": "창문 닦기"} → (None, '모르는 기술: 창문 닦기')
# 서랍을 열겠습니다! → (None, '형식이 다르다')
