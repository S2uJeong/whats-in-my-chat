from app.domain import ROLE_LABEL, Annotation, Message, MessageKind, Role


def format_message(m: Message, anns: list[Annotation]) -> str:
    head = f"[#{m.seq} {m.sent_at:%Y-%m-%d %H:%M}]"
    if m.kind == MessageKind.SYSTEM or m.speaker_name is None:
        who = "(시스템)"
    else:
        who = f"{m.speaker_name}({ROLE_LABEL[m.role or Role.OTHER]})"
    notes = "".join(
        f" ⟨날짜{'(추정)' if a.estimated else ''}: {a.value}⟩" for a in anns if a.kind == "date")
    return f"{head} {who}: {m.content}{notes}"
