from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class MessageKind(StrEnum):
    TEXT = "text"
    SYSTEM = "system"
    MEDIA = "media"
    PAY = "pay"


class Role(StrEnum):
    ME = "me"
    FRIEND = "friend"
    OTHER = "other"


ROLE_LABEL = {Role.ME: "나", Role.FRIEND: "친구", Role.OTHER: "기타"}


class QuestionType(StrEnum):
    FACT_LOOKUP = "fact_lookup"
    SPEAKER_STATEMENT = "speaker_statement"
    PER_SPEAKER_STATE = "per_speaker_state"
    SCHEDULE = "schedule"
    OTHER = "other"


@dataclass(frozen=True)
class RawMessage:
    sent_at: datetime
    speaker: str | None
    content: str
    kind: MessageKind


@dataclass
class ParsedFile:
    room_name: str | None
    messages: list[RawMessage]
    source_type: str


@dataclass
class Message:
    id: int
    conversation_id: int
    seq: int
    sent_at: datetime
    speaker_id: int | None
    speaker_name: str | None
    role: Role | None
    kind: MessageKind
    content: str


@dataclass
class Annotation:
    message_id: int
    kind: str
    value: str
    estimated: bool
    source: str
    version: int


@dataclass
class Citation:
    seq: int
    quote: str


@dataclass
class Claim:
    text: str
    citations: list[Citation]
    unverified: bool = False


@dataclass
class Answer:
    answer: str
    claims: list[Claim]
    not_found: bool

    @classmethod
    def from_dict(cls, d: dict) -> "Answer":
        claims = [Claim(str(c.get("text", "")),
                        [Citation(int(x["seq"]), str(x.get("quote", ""))) for x in c.get("citations") or []],
                        bool(c.get("unverified", False)))
                  for c in d.get("claims") or []]
        return cls(str(d.get("answer", "")), claims, bool(d.get("not_found", False)))
