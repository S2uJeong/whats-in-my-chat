from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from app.domain import RawMessage

MAX_BACKTRACK = 50
MIN_CONFIDENT = 20


class MergeStatus(StrEnum):
    FIRST = "first"
    OVERLAP = "overlap"
    APPENDED_WITH_GAP = "appended_with_gap"
    NO_NEW = "no_new"
    CONFLICT = "conflict"


@dataclass
class MergeResult:
    new: list[RawMessage]
    status: MergeStatus
    suspect_other_room: bool


def _key(m: RawMessage):
    return (m.sent_at.replace(second=0, microsecond=0), m.speaker, m.content.strip(), m.kind)


def _is_subsequence(sub: list, seq: list) -> bool:
    it = iter(seq)
    return all(x in it for x in sub)


def _suspect(existing, incoming) -> bool:
    a = {m.speaker for m in existing if m.speaker}
    b = {m.speaker for m in incoming if m.speaker}
    if not a or not b:
        return False
    return len(a & b) / len(a | b) < 0.5


def merge(existing: list[RawMessage], incoming: list[RawMessage]) -> MergeResult:
    if not existing:
        return MergeResult(list(incoming), MergeStatus.FIRST, False)
    suspect = _suspect(existing, incoming)
    ek = [_key(m) for m in existing]
    nk = [_key(m) for m in incoming]

    # Overlap: find a position q in incoming equal to the last existing message whose
    # preceding run matches existing backwards until the start of either list (or long enough).
    best_q, best_len = None, 0
    for q in range(len(nk)):
        if nk[q] != ek[-1]:
            continue
        k = 0
        while k < MAX_BACKTRACK and q - k >= 0 and len(ek) - 1 - k >= 0 and nk[q - k] == ek[-1 - k]:
            k += 1
        reached_edge = q - k < 0 or len(ek) - 1 - k < 0
        if (reached_edge or k >= MIN_CONFIDENT) and k >= best_len:
            best_q, best_len = q, k
    if best_q is not None:
        new = list(incoming[best_q + 1:])
        return MergeResult(new, MergeStatus.OVERLAP if new else MergeStatus.NO_NEW, suspect)

    if incoming and incoming[0].sent_at > existing[-1].sent_at:
        return MergeResult(list(incoming), MergeStatus.APPENDED_WITH_GAP, suspect)
    if incoming and incoming[-1].sent_at <= existing[-1].sent_at and _is_subsequence(nk, ek):
        return MergeResult([], MergeStatus.NO_NEW, suspect)
    return MergeResult([], MergeStatus.CONFLICT, suspect)
