from __future__ import annotations

import csv
import io
import re
from datetime import datetime

from app.domain import ParsedFile, RawMessage
from app.parsers.classify import classify

_NAME = re.compile(r"^KakaoTalk_Chat_(.+)_\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}\.csv$")


class KakaoCsvParser:
    source_type = "kakao_csv"

    def detect(self, name: str, data: bytes) -> bool:
        head = data[:64].decode("utf-8-sig", errors="replace")
        return head.startswith("Date,User,Message")

    def parse(self, name: str, data: bytes) -> ParsedFile:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        msgs = []
        for row in reader:
            kind, text = classify(row["Message"].rstrip(" "))
            msgs.append(RawMessage(datetime.strptime(row["Date"], "%Y-%m-%d %H:%M:%S"), row["User"], text, kind))
        m = _NAME.match(name)
        return ParsedFile(m.group(1) if m else None, msgs, self.source_type)
