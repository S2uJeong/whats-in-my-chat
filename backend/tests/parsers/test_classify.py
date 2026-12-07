import pytest

from app.domain import MessageKind
from app.parsers.classify import classify


@pytest.mark.parametrize("raw,kind,clean", [
    ("이모티콘", MessageKind.MEDIA, "이모티콘"),
    ("이모티콘 다들힘내잉", MessageKind.TEXT, "다들힘내잉"),
    ("사진", MessageKind.MEDIA, "사진"),
    ("사진 3장", MessageKind.MEDIA, "사진 3장"),
    ("동영상", MessageKind.MEDIA, "동영상"),
    ("14,000원을 보냈어요. 송금 받기 전까지…", MessageKind.PAY, "14,000원을 보냈어요. 송금 받기 전까지…"),
    ("14,000원을 받았어요. *(안내)", MessageKind.PAY, "14,000원을 받았어요. *(안내)"),
    ("샵검색: #플랩", MessageKind.TEXT, "샵검색: #플랩"),
    ("사진 찍자", MessageKind.TEXT, "사진 찍자"),
])
def test_classify(raw, kind, clean):
    assert classify(raw) == (kind, clean)
