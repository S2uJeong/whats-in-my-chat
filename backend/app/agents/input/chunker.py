from app.domain import Message


def split_chunks(msgs: list[Message], gap_minutes: int, max_messages: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = prev = None
    size = 0
    for m in msgs:
        new = start is None or size >= max_messages or \
            (m.sent_at - prev.sent_at).total_seconds() > gap_minutes * 60
        if new:
            if start is not None:
                out.append((start, prev.seq))
            start, size = m.seq, 0
        prev = m
        size += 1
    if start is not None:
        out.append((start, prev.seq))
    return out
