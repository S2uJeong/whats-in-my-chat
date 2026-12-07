from __future__ import annotations

import re
from datetime import date, timedelta

from app.domain import Annotation, Message, MessageKind

WD = "월화수목금토일"
_DAYWORD = {"오늘": 0, "내일": 1, "모레": 2, "어제": -1}
_THIS_WEEK = re.compile(r"이번\s?주\s*([월화수목금토일])(?:요일|욜)")
_NEXT_WEEK = re.compile(r"(?:담주|다음\s?주)\s*([월화수목금토일])(?:요일|욜)")
_MONTH_DAY = re.compile(r"(\d{1,2})월\s*(\d{1,2})일")
_BARE_DAY = re.compile(r"(?<![\d월])(?<!월 )(\d{1,2})일(?!차|주일)")
_WORD = re.compile("|".join(_DAYWORD))


def fmt(d: date) -> str:
    return f"{d.isoformat()}({WD[d.weekday()]})"


def _nearest_day(base: date, day: int) -> date | None:
    y, m = base.year, base.month
    for _ in range(3):
        try:
            cand = date(y, m, day)
            if cand >= base:
                return cand
        except ValueError:
            pass
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return None


class RelativeDateEnricher:
    name = "relative_date"
    version = 1
    cases = ["demo_relative_saturday"]

    def applies(self, msg: Message) -> bool:
        return msg.kind == MessageKind.TEXT

    def enrich(self, msg: Message) -> list[Annotation]:
        d = msg.sent_at.date()
        text = msg.content
        found: list[tuple[int, date, bool]] = []
        monday = d - timedelta(days=d.weekday())
        for m in _THIS_WEEK.finditer(text):
            found.append((m.start(), monday + timedelta(days=WD.index(m.group(1))), False))
        for m in _NEXT_WEEK.finditer(text):
            found.append((m.start(), monday + timedelta(days=7 + WD.index(m.group(1))), False))
        for m in _WORD.finditer(text):
            found.append((m.start(), d + timedelta(days=_DAYWORD[m.group(0)]), False))
        masked = text
        for m in _MONTH_DAY.finditer(text):
            try:
                cand = date(d.year, int(m.group(1)), int(m.group(2)))
            except ValueError:
                continue
            if (d - cand).days > 180:
                cand = cand.replace(year=d.year + 1)
            found.append((m.start(), cand, False))
            masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
        for m in _BARE_DAY.finditer(masked):
            cand = _nearest_day(d, int(m.group(1)))
            if cand:
                found.append((m.start(), cand, True))
        out, seen = [], set()
        for _, day, est in sorted(found, key=lambda x: x[0]):
            v = fmt(day)
            if v not in seen:
                seen.add(v)
                out.append(Annotation(msg.id, "date", v, est, self.name, self.version))
        return out
