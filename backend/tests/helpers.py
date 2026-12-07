from datetime import datetime, timedelta

from app.domain import MessageKind, RawMessage, Role
from app.store.repo import append_messages, create_conversation, create_upload, upsert_speakers


def seed(conn, rows, roles=None, start=datetime(2026, 11, 23, 19, 0), step_minutes=1):
    """rows: list of (speaker, content) or (speaker, content, datetime)."""
    roles = roles or {"최수정": Role.ME, "다라": Role.FRIEND, "마바": Role.FRIEND}
    cid = create_conversation(conn, "방", "kakao_txt")
    upsert_speakers(conn, cid, roles)
    up = create_upload(conn, cid, "a.txt")
    raws = []
    for i, r in enumerate(rows):
        at = r[2] if len(r) > 2 else start + timedelta(minutes=step_minutes * i)
        raws.append(RawMessage(at, r[0], r[1], MessageKind.TEXT))
    append_messages(conn, cid, up, raws)
    return cid
