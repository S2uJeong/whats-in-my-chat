from pathlib import Path

import pytest

from app.parsers.archive import parse_upload
from app.parsers.base import UnsupportedFormat

F = Path(__file__).parent.parent / "fixtures"
TXT, CSV, ZIP = F / "kakao_mobile.txt", F / "kakao_pc.csv", F / "kakao_mobile.zip"


def test_parse_upload_routes_by_content():
    assert parse_upload("a.txt", TXT.read_bytes()).source_type == "kakao_txt"
    assert parse_upload("a.csv", CSV.read_bytes()).source_type == "kakao_csv"
    pf = parse_upload("Kakaotalk_Chat_가나.zip", ZIP.read_bytes())
    assert pf.source_type == "kakao_txt" and len(pf.messages) > 5


def test_parse_upload_unknown():
    with pytest.raises(UnsupportedFormat):
        parse_upload("a.json", b"{}")
