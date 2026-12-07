from datetime import datetime

from app.domain import Annotation, Message, MessageKind, Role
from app.prompting.format import format_message


def msg(seq, at, name, role, text, kind=MessageKind.TEXT):
    return Message(1, 1, seq, datetime.fromisoformat(at), 1, name, role, kind, text)


def test_format_with_annotation():
    m = msg(300, "2026-11-23 19:21", "최수정", Role.ME, "이번주 토욜 ㄱ")
    a = Annotation(1, "date", "2026-11-28(토)", False, "relative_date", 1)
    assert format_message(m, [a]) == "[#300 2026-11-23 19:21] 최수정(나): 이번주 토욜 ㄱ ⟨날짜: 2026-11-28(토)⟩"


def test_format_estimated_and_friend():
    m = msg(5, "2026-10-15 11:19", "다라", Role.FRIEND, "29일이긴해")
    a = Annotation(1, "date", "2026-10-29(목)", True, "relative_date", 1)
    assert format_message(m, [a]) == "[#5 2026-10-15 11:19] 다라(친구): 29일이긴해 ⟨날짜(추정): 2026-10-29(목)⟩"


def test_format_system():
    m = msg(1, "2026-06-29 18:42", None, None, "다라님이 초대했습니다.", MessageKind.SYSTEM)
    assert format_message(m, []) == "[#1 2026-06-29 18:42] (시스템): 다라님이 초대했습니다."
