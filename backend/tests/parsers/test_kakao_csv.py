from datetime import datetime
from pathlib import Path

from app.domain import MessageKind
from app.parsers.kakao_csv import KakaoCsvParser

CSV = Path(__file__).parent.parent / "fixtures" / "kakao_pc.csv"


def test_csv_seconds_and_multiline():
    pf = KakaoCsvParser().parse("KakaoTalk_Chat_그룹채팅_2026-12-07-12-22-43.csv", CSV.read_bytes())
    assert pf.room_name == "그룹채팅"
    assert pf.source_type == "kakao_csv"
    assert pf.messages[0].sent_at == datetime(2026, 6, 11, 13, 36, 16)
    assert pf.messages[0].speaker == "가나"
    assert "가상스시 선릉점\n" in [m.content for m in pf.messages]


def test_csv_classifies():
    pf = KakaoCsvParser().parse("x.csv", CSV.read_bytes())
    kinds = [m.kind for m in pf.messages]
    assert MessageKind.MEDIA in kinds and MessageKind.PAY in kinds
    assert pf.room_name is None
