from __future__ import annotations

from typing import Protocol

from app.domain import ParsedFile


class UnsupportedFormat(Exception):
    def __init__(self, line_no: int, line: str):
        super().__init__(f"unsupported format at line {line_no}: {line!r}")
        self.line_no = line_no
        self.line = line


class Parser(Protocol):
    source_type: str

    def detect(self, name: str, data: bytes) -> bool: ...

    def parse(self, name: str, data: bytes) -> ParsedFile: ...


def registry() -> list[Parser]:
    from app.parsers.kakao_csv import KakaoCsvParser
    from app.parsers.kakao_txt import KakaoTxtParser

    return [KakaoTxtParser(), KakaoCsvParser()]
