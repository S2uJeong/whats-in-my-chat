from __future__ import annotations

import re
from datetime import date, timedelta

from app.domain import Annotation, Message, MessageKind

WD = "월화수목금토일"
_W = r"([월화수목금토일])(?:요일|욜)"
_THIS_WEEK = re.compile(r"이번\s?주\s*" + _W)
_NEXT_WEEK = re.compile(r"(?:담주|다음\s?주)\s*" + _W)
_LAST_WEEK = re.compile(r"(?:지난\s?주|저번\s?주)\s*" + _W)
_BARE_WEEKDAY = re.compile(_W)
_MONTH_DAY = re.compile(r"(\d{1,2})월\s*(\d{1,2})일")
# A bare "N일" that is a day of month, not a duration/count ("3일 동안", "2일 전", "1일1식", "30일 챌린지").
_BARE_DAY = re.compile(r"(?<![\d월])(?<!월 )(\d{1,2})일(?!차|주일|\d|\s*(?:동안|간|전|후|뒤|째|만에|챌린지|장))")
_DAYWORDS = [(re.compile(r"오늘(?!날)"), 0), (re.compile(r"내일"), 1), (re.compile(r"(?<![가-힣])낼"), 1),
             (re.compile(r"모레"), 2), (re.compile(r"그저께|그제"), -2), (re.compile(r"(?<!그)어제"), -1)]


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


def _mask(text: str, m: re.Match) -> str:
    return text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]


class RelativeDateEnricher:
    name = "relative_date"
    version = 2
    cases = ["demo_relative_saturday"]

    def applies(self, msg: Message) -> bool:
        return msg.kind == MessageKind.TEXT

    def enrich(self, msg: Message) -> list[Annotation]:
        d = msg.sent_at.date()
        text = masked = msg.content
        found: list[tuple[int, date, bool]] = []
        monday = d - timedelta(days=d.weekday())
        for pattern, offset in ((_THIS_WEEK, 0), (_NEXT_WEEK, 7), (_LAST_WEEK, -7)):
            for m in pattern.finditer(text):
                found.append((m.start(), monday + timedelta(days=offset + WD.index(m.group(1))), False))
                masked = _mask(masked, m)
        for pattern, delta in _DAYWORDS:
            for m in pattern.finditer(text):
                found.append((m.start(), d + timedelta(days=delta), False))
        explicit = False
        for m in _MONTH_DAY.finditer(text):
            try:
                cand = date(d.year, int(m.group(1)), int(m.group(2)))
            except ValueError:
                continue
            if (d - cand).days > 180:
                cand = cand.replace(year=d.year + 1)
            elif (cand - d).days > 180:
                cand = cand.replace(year=d.year - 1)
            found.append((m.start(), cand, False))
            masked = _mask(masked, m)
            explicit = True
        for m in _BARE_DAY.finditer(masked):
            cand = _nearest_day(d, int(m.group(1)))
            if cand:
                found.append((m.start(), cand, True))
        if not explicit:  # "7월 31일 금요일": the weekday just restates the explicit date
            for m in _BARE_WEEKDAY.finditer(masked):
                ahead = (WD.index(m.group(1)) - d.weekday()) % 7
                found.append((m.start(), d + timedelta(days=ahead), True))
        out, seen = [], set()
        for _, day, est in sorted(found, key=lambda x: x[0]):
            v = fmt(day)
            if v not in seen:
                seen.add(v)
                out.append(Annotation(msg.id, "date", v, est, self.name, self.version))
        return out
