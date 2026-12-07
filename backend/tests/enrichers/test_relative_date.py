from datetime import datetime

import pytest

from app.agents.input.enrichers.relative_date import RelativeDateEnricher
from app.domain import Message, MessageKind, Role


def msg(sent, text, mid=1, seq=1, kind=MessageKind.TEXT):
    return Message(mid, 1, seq, datetime.fromisoformat(sent + "T19:21"), 1, "가나", Role.ME, kind, text)


@pytest.mark.parametrize("sent,text,expected,est", [
    ("2026-11-23", "이번주 토욜 ㄱ", ["2026-11-28(토)"], False),
    ("2026-11-25", "옹 그럼 담주 수욜쯤에", ["2026-12-02(수)"], False),
    ("2026-11-25", "다음 주 금요일 어때", ["2026-12-04(금)"], False),
    ("2026-10-15", "29일이긴해", ["2026-10-29(목)"], True),
    ("2026-10-30", "3일 어때", ["2026-11-03(화)"], True),
    ("2026-07-31", "내일 보자", ["2026-08-01(토)"], False),
    ("2026-07-31", "오늘이여유", ["2026-07-31(금)"], False),
    ("2026-11-25", "나 내년 1월 12일", ["2027-01-12(화)"], False),
    ("2026-06-29", "7월 31일 금요일 달똥해주세욥", ["2026-07-31(금)"], False),
    ("2026-10-15", "11:45 ~ 1300 !!", [], False),
    ("2026-07-20", "아직 경력이 2년 반 정도라", [], False),
    ("2026-06-12", "오 2:1 이겼네", [], False),
    ("2026-06-11", "헬스한지 일주일이라", [], False),
    ("2026-07-20", "3년차라서", [], False),
    ("2027-01-05", "12월 31일에 뭐했어", ["2026-12-31(목)"], False),
    ("2026-11-23", "3일 동안 아팠어", [], False),
    ("2026-11-23", "2일 전에 봤잖아", [], False),
    ("2026-11-23", "1일1식 하는 중", [], False),
    ("2026-11-23", "30일 챌린지", [], False),
    ("2026-11-23", "오늘날 사람들은", [], False),
    ("2026-11-23", "토요일에 보자", ["2026-11-28(토)"], True),
    ("2026-11-23", "낼 봐", ["2026-11-24(화)"], False),
    ("2026-11-25", "그저께 만났잖아", ["2026-11-23(월)"], False),
    ("2026-11-25", "지난주 금요일에", ["2026-11-20(금)"], False),
    ("2026-06-29", "7월 31일 금요일 달똥", ["2026-07-31(금)"], False),
    ("2026-11-23", "다음주 토요일", ["2026-12-05(토)"], False),
])
def test_relative_date(sent, text, expected, est):
    anns = RelativeDateEnricher().enrich(msg(sent, text))
    assert [a.value for a in anns] == expected
    assert all(a.estimated == est for a in anns)
    assert all(a.kind == "date" and a.source == "relative_date" for a in anns)


def test_applies_only_to_text():
    e = RelativeDateEnricher()
    assert e.applies(msg("2026-07-31", "내일"))
    assert not e.applies(msg("2026-07-31", "내일", kind=MessageKind.SYSTEM))
