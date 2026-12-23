"""들은 말을 정책이 아는 명령으로 바꾸거나, 되묻거나, 멈춘다."""
import re

COLORS = {"빨간": ["빨간", "빨강", "붉은", "레드"], "초록": ["초록", "녹색", "그린"]}
STOP = ["멈춰", "그만", "정지", "스톱", "잠깐"]

def understand(text):
    """(할 일, 색 또는 되물을 말)을 돌려준다. 할 일은 '멈춤', '집기', '되묻기' 가운데 하나다."""
    text = re.sub(r"[^가-힣 ]", "", text)
    if any(word in text for word in STOP):
        return "멈춤", None   # 다른 말이 섞여 있어도 멈추는 것이 먼저다
    # "빨간 거 말고"를 지운다
    text = re.sub(r"\S+(색|\s?블록|\s?거|\s?것)?\s?(말고|빼고|아니고)", "", text)
    if re.search(r"(하지|옮기지|집지|건드리지)\s?(마|말)", text):
        return "되묻기", "움직이지 않을게요. 다른 일을 시키려면 색을 말해 주세요."
    found = [color for color, words in COLORS.items() if any(word in text for word in words)]
    if len(found) == 1:
        return "집기", found[0]
    return "되묻기", "빨간 블록인가요, 초록 블록인가요?"
