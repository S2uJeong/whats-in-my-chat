import re

from app.domain import MessageKind

_MEDIA = re.compile(r"^(이모티콘|사진|동영상|사진 \d+장)$")
_PAY = ("원을 보냈어요", "원을 받았어요")


def classify(content: str) -> tuple[MessageKind, str]:
    if _MEDIA.match(content):
        return MessageKind.MEDIA, content
    if content.startswith("이모티콘 "):
        return MessageKind.TEXT, content[len("이모티콘 "):]
    if any(p in content for p in _PAY) or content.startswith("정산 내용을 확인해주세요"):
        return MessageKind.PAY, content
    return MessageKind.TEXT, content
