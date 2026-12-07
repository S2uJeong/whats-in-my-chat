from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import sqlite_vec

from app.domain import Annotation, Message, MessageKind, RawMessage, Role

USER = "local"


def _now(now: datetime | None = None) -> str:
    return (now or datetime.now()).isoformat(timespec="seconds")


def create_conversation(conn, room_name, source_type) -> int:
    t = _now()
    cur = conn.execute(
        "insert into conversations(user_id, room_name, source_type, created_at, updated_at) values (?,?,?,?,?)",
        (USER, room_name, source_type, t, t))
    conn.commit()
    return cur.lastrowid


def set_status(conn, conversation_id, status) -> None:
    conn.execute("update conversations set status=?, updated_at=? where id=?", (status, _now(), conversation_id))
    conn.commit()


def get_status(conn, conversation_id) -> str | None:
    row = conn.execute("select status from conversations where id=?", (conversation_id,)).fetchone()
    return row[0] if row else None


def upsert_speakers(conn, conversation_id, roles: dict[str, Role]) -> dict[str, int]:
    for name, role in roles.items():
        conn.execute(
            "insert into speakers(user_id, conversation_id, name, role) values (?,?,?,?) "
            "on conflict(conversation_id, name) do update set role=excluded.role",
            (USER, conversation_id, name, Role(role).value))
    conn.commit()
    return {n: i for i, n in conn.execute("select id, name from speakers where conversation_id=?", (conversation_id,))}


def speaker_roles(conn, conversation_id) -> dict[str, Role]:
    return {n: Role(r) for n, r in conn.execute(
        "select name, role from speakers where conversation_id=? order by id", (conversation_id,))}


def me_names(conn) -> set[str]:
    return {r[0] for r in conn.execute("select distinct name from speakers where role=?", (Role.ME.value,))}


def create_upload(conn, conversation_id, filename, now: datetime | None = None) -> int:
    cur = conn.execute(
        "insert into uploads(user_id, conversation_id, original_filename, uploaded_at) values (?,?,?,?)",
        (USER, conversation_id, filename, _now(now)))
    conn.commit()
    return cur.lastrowid


def finish_upload(conn, upload_id, added_count) -> None:
    conn.execute("update uploads set added_count=? where id=?", (added_count, upload_id))
    conn.commit()


def append_messages(conn, conversation_id, upload_id, msgs: list[RawMessage]) -> list[int]:
    ids = {n: i for i, n in conn.execute("select id, name from speakers where conversation_id=?", (conversation_id,))}
    seq = conn.execute("select coalesce(max(seq), 0) from messages where conversation_id=?",
                       (conversation_id,)).fetchone()[0]
    out = []
    for m in msgs:
        seq += 1
        cur = conn.execute(
            "insert into messages(user_id, conversation_id, seq, sent_at, speaker_id, kind, content, upload_id) "
            "values (?,?,?,?,?,?,?,?)",
            (USER, conversation_id, seq, m.sent_at.isoformat(timespec="seconds"),
             ids.get(m.speaker) if m.speaker else None, m.kind.value, m.content, upload_id))
        out.append(cur.lastrowid)
    conn.commit()
    return out


def _row_to_message(r) -> Message:
    return Message(r[0], r[1], r[2], datetime.fromisoformat(r[3]), r[4], r[5],
                   Role(r[6]) if r[6] else None, MessageKind(r[7]), r[8])


_MSG_SELECT = ("select m.id, m.conversation_id, m.seq, m.sent_at, m.speaker_id, s.name, s.role, m.kind, m.content "
               "from messages m left join speakers s on s.id = m.speaker_id ")


def messages(conn, conversation_id, seq_from=None, seq_to=None) -> list[Message]:
    q = _MSG_SELECT + "where m.conversation_id=? and m.seq >= ? and m.seq <= ? order by m.seq"
    rows = conn.execute(q, (conversation_id, seq_from or 0, seq_to if seq_to is not None else 1 << 62))
    return [_row_to_message(r) for r in rows]


def messages_by_ids(conn, ids: list[int]) -> list[Message]:
    if not ids:
        return []
    q = _MSG_SELECT + f"where m.id in ({','.join('?' * len(ids))}) order by m.seq"
    return [_row_to_message(r) for r in conn.execute(q, ids)]


def list_conversations(conn) -> list[dict]:
    rows = conn.execute(
        "select c.id, c.room_name, c.status, max(u.uploaded_at) as last_up, "
        "(select count(*) from speakers s where s.conversation_id=c.id) "
        "from conversations c left join uploads u on u.conversation_id=c.id "
        "where c.user_id=? group by c.id order by last_up desc", (USER,)).fetchall()
    return [{"id": r[0], "room_name": r[1], "status": r[2],
             "display_name": datetime.fromisoformat(r[3]).strftime("%Y-%m-%d %H:%M") if r[3] else None,
             "participant_count": r[4]} for r in rows]


def delete_conversation(conn, conversation_id) -> None:
    conn.execute("delete from conversations where id=?", (conversation_id,))
    conn.commit()


def add_annotations(conn, anns: list[Annotation]) -> None:
    conn.executemany(
        "insert into annotations(user_id, message_id, kind, value, estimated, source, version) values (?,?,?,?,?,?,?)",
        [(USER, a.message_id, a.kind, a.value, int(a.estimated), a.source, a.version) for a in anns])
    conn.commit()


def annotations_for(conn, message_ids: list[int]) -> dict[int, list[Annotation]]:
    out: dict[int, list[Annotation]] = {}
    if not message_ids:
        return out
    q = ("select message_id, kind, value, estimated, source, version from annotations "
         f"where message_id in ({','.join('?' * len(message_ids))}) order by id")
    for r in conn.execute(q, message_ids):
        out.setdefault(r[0], []).append(Annotation(r[0], r[1], r[2], bool(r[3]), r[4], r[5]))
    return out


def save_chunk(conn, conversation_id, seq_start, seq_end, summary, tags, embedding) -> int:
    cur = conn.execute(
        "insert into chunks(user_id, conversation_id, seq_start, seq_end, summary, tags) values (?,?,?,?,?,?)",
        (USER, conversation_id, seq_start, seq_end, summary, json.dumps(tags, ensure_ascii=False)))
    conn.execute("insert into chunk_vec(chunk_id, conversation_id, embedding) values (?, ?, ?)",
                 (cur.lastrowid, conversation_id, sqlite_vec.serialize_float32(embedding)))
    conn.commit()
    return cur.lastrowid


def chunks(conn, conversation_id) -> list[dict]:
    return [{"id": r[0], "seq_start": r[1], "seq_end": r[2], "summary": r[3], "tags": json.loads(r[4])}
            for r in conn.execute("select id, seq_start, seq_end, summary, tags from chunks "
                                  "where conversation_id=? order by seq_start", (conversation_id,))]


def delete_chunks_from(conn, conversation_id, seq: int) -> None:
    conn.execute("delete from chunks where conversation_id=? and seq_end >= ?", (conversation_id, seq))
    conn.commit()


def save_qa(conn, conversation_id, question, answer_json, verdict_json, retries, tokens) -> int:
    cur = conn.execute(
        "insert into qa_logs(user_id, conversation_id, question, answer_json, verdict_json, retries, tokens, created_at) "
        "values (?,?,?,?,?,?,?,?)",
        (USER, conversation_id, question, answer_json, verdict_json, retries, json.dumps(tokens), _now()))
    conn.commit()
    return cur.lastrowid
