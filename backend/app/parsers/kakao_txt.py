from __future__ import annotations

import re
from datetime import datetime

from app.domain import MessageKind, ParsedFile, RawMessage
from app.parsers.base import UnsupportedFormat
from app.parsers.classify import classify

_TS = r"^(\d{4})\. (\d{1,2})\. (\d{1,2})\. (오전|오후) (\d{1,2}):(\d{2})"
_MSG = re.compile(_TS + r", (.+?) : (.*)$")
_SYS = re.compile(_TS + r": (.*)$")
_DATE_SEP = re.compile(r"^\d{4}년 \d{1,2}월 \d{1,2}일 .요일$")


def _ts(m: re.Match) -> datetime:
    y, mo, d, ampm, h, mi = m.group(1, 2, 3, 4, 5, 6)
    hour = int(h) % 12 + (12 if ampm == "오후" else 0)
    return datetime(int(y), int(mo), int(d), hour, int(mi))


class KakaoTxtParser:
    source_type = "kakao_txt"

    def detect(self, name: str, data: bytes) -> bool:
        if not name.lower().endswith(".txt"):
            return False
        lines = data.decode("utf-8-sig", errors="replace").splitlines()[:50]
        return any(_MSG.match(l) or _SYS.match(l) for l in lines) or (
            len(lines) > 1 and lines[1].startswith("저장한 날짜")
        )

    def parse(self, name: str, data: bytes) -> ParsedFile:
        lines = data.decode("utf-8-sig").splitlines()
        room = lines[0].strip() if lines else None
        out: list[dict] = []
        for i, line in enumerate(lines, start=1):
            if i == 1 or (i == 2 and line.startswith("저장한 날짜")):
                continue
            if m := _MSG.match(line):
                out.append({"at": _ts(m), "sp": m.group(7), "body": [m.group(8)]})
            elif m := _SYS.match(line):
                out.append({"at": _ts(m), "sp": None, "body": [m.group(7)]})
            elif _DATE_SEP.match(line):
                continue
            elif out:
                out[-1]["body"].append(line)
            elif line.strip():
                raise UnsupportedFormat(i, line)
        msgs = []
        for o in out:
            body = list(o["body"])
            while len(body) > 1 and not body[-1].strip():
                body.pop()
            text = "\n".join(body).rstrip()
            if o["sp"] is None:
                kind, text = MessageKind.SYSTEM, text
            else:
                kind, text = classify(text)
            msgs.append(RawMessage(o["at"], o["sp"], text, kind))
        return ParsedFile(room, msgs, self.source_type)
