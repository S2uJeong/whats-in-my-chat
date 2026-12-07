from pathlib import Path

import pytest

from app.domain import MessageKind
from app.parsers.base import UnsupportedFormat
from app.parsers.kakao_txt import KakaoTxtParser

FIXTURE = Path(__file__).parent.parent / "fixtures" / "kakao_mobile.txt"


@pytest.fixture(scope="module")
def pf():
    return KakaoTxtParser().parse("Talk_x.txt", FIXTURE.read_bytes())


def find(pf, text):
    return next(m for m in pf.messages if text in m.content)


def test_parses_header_and_messages(pf):
    assert pf.room_name == "Talk_2026.8.1 19:34-1.txt"
    assert pf.source_type == "kakao_txt"
    assert pf.messages[0].kind == MessageKind.SYSTEM and pf.messages[0].speaker is None


def test_midnight_and_noon(pf):
    m = find(pf, "자정 메시지")
    assert (m.sent_at.hour, m.sent_at.minute) == (0, 4)
    assert find(pf, "정오 메시지").sent_at.hour == 12


def test_multiline_message_joined_without_trailing_blank(pf):
    m = find(pf, "[네이버지도]")
    assert m.content == "[네이버지도]\n가상양갈비\n서울 성동구 가상로 1\nhttps://naver.me/xxxx"


def test_colon_inside_content(pf):
    m = find(pf, "시간 : 7시")
    assert m.speaker == "가나" and m.content == "시간 : 7시"


def test_emoji_speaker_name(pf):
    assert "진주💙" in {m.speaker for m in pf.messages}


def test_pay_message_kind(pf):
    m = find(pf, "정산 내용을 확인해주세요")
    assert m.kind == MessageKind.PAY and m.content.endswith("송금해주세요.")


def test_same_minute_duplicates_kept(pf):
    assert sum(1 for m in pf.messages if m.content == "ㅋㅋ") == 2


def test_emoticon_with_trailing_space_is_media(pf):
    assert any(m.kind == MessageKind.MEDIA and m.content == "이모티콘" for m in pf.messages)


def test_unknown_line_raises():
    bad = "제목\n저장한 날짜 : 2026. 12. 7. 오후 12:20\n\n7/22/26, 12:36 PM - 가나: hi\n".encode()
    with pytest.raises(UnsupportedFormat) as e:
        KakaoTxtParser().parse("x.txt", bad)
    assert e.value.line_no == 4


def test_detect():
    assert KakaoTxtParser().detect("Talk_x.txt", FIXTURE.read_bytes())
    assert not KakaoTxtParser().detect("x.csv", b"Date,User,Message\n")
