from datetime import datetime

from app.domain import Annotation, Role
from app.store.repo import (add_annotations, annotations_for, append_messages, chunks,
                            create_conversation, create_upload, delete_conversation,
                            get_status, list_conversations, me_names, messages, save_chunk,
                            set_status, speaker_roles, upsert_speakers)
from tests.conftest import raw


def _setup(conn, name="방"):
    cid = create_conversation(conn, name, "kakao_txt")
    up = create_upload(conn, cid, "a.txt")
    upsert_speakers(conn, cid, {"가나": Role.ME, "다라": Role.FRIEND})
    return cid, up


def test_append_assigns_seq_and_user_id(conn):
    cid, up = _setup(conn)
    append_messages(conn, cid, up, [raw("가나", "a"), raw("다라", "b")])
    append_messages(conn, cid, up, [raw("가나", "c")])
    ms = messages(conn, cid)
    assert [m.seq for m in ms] == [1, 2, 3]
    assert ms[1].speaker_name == "다라" and ms[1].role == Role.FRIEND
    assert conn.execute("select distinct user_id from messages").fetchall() == [("local",)]


def test_messages_range(conn):
    cid, up = _setup(conn)
    append_messages(conn, cid, up, [raw("가나", str(i)) for i in range(5)])
    assert [m.seq for m in messages(conn, cid, 2, 4)] == [2, 3, 4]


def test_list_display_name_is_latest_upload(conn):
    cid = create_conversation(conn, "방", "kakao_txt")
    upsert_speakers(conn, cid, {"가나": Role.ME, "다라": Role.FRIEND})
    create_upload(conn, cid, "a.txt", now=datetime(2026, 12, 3, 21, 40))
    create_upload(conn, cid, "b.txt", now=datetime(2026, 12, 7, 12, 15))
    other = create_conversation(conn, "다른방", "kakao_csv")
    create_upload(conn, other, "c.csv", now=datetime(2026, 12, 5, 9, 0))
    rows = list_conversations(conn)
    assert [r["id"] for r in rows] == [cid, other]
    assert rows[0]["display_name"] == "2026-12-07 12:15"
    assert rows[0]["participant_count"] == 2 and rows[0]["room_name"] == "방"


def test_status(conn):
    cid, _ = _setup(conn)
    set_status(conn, cid, "processing")
    assert get_status(conn, cid) == "processing"


def test_speaker_roles_update(conn):
    cid, _ = _setup(conn)
    upsert_speakers(conn, cid, {"다라": Role.OTHER, "마바": Role.FRIEND})
    assert speaker_roles(conn, cid) == {"가나": Role.ME, "다라": Role.OTHER, "마바": Role.FRIEND}


def test_delete_cascades(conn):
    cid, up = _setup(conn)
    ids = append_messages(conn, cid, up, [raw("가나", "양갈비 먹니")])
    add_annotations(conn, [Annotation(ids[0], "date", "2026-11-28(토)", False, "relative_date", 1)])
    save_chunk(conn, cid, 1, 1, "s", ["약속"], [0.1] * 1024)
    delete_conversation(conn, cid)
    for t in ["messages", "speakers", "annotations", "chunks", "uploads", "conversations", "chunk_vec"]:
        assert conn.execute(f"select count(*) from {t}").fetchone()[0] == 0, t
    assert conn.execute("select count(*) from messages_fts where messages_fts match '양갈비'").fetchone()[0] == 0


def test_me_names_across_rooms(conn):
    _setup(conn, "방1")
    c2 = create_conversation(conn, "방2", "kakao_txt")
    upsert_speakers(conn, c2, {"가나": Role.ME, "하하": Role.FRIEND})
    assert me_names(conn) == {"가나"}


def test_fts_trigram_finds_korean(conn):
    cid, up = _setup(conn)
    append_messages(conn, cid, up, [raw("가나", "혹시 양갈비 먹니"), raw("다라", "아니")])
    rows = conn.execute("select rowid from messages_fts where messages_fts match '양갈비'").fetchall()
    assert len(rows) == 1


def test_annotations_and_chunks_roundtrip(conn):
    cid, up = _setup(conn)
    ids = append_messages(conn, cid, up, [raw("가나", "이번주 토욜")])
    add_annotations(conn, [Annotation(ids[0], "date", "2026-11-28(토)", True, "relative_date", 1)])
    a = annotations_for(conn, ids)[ids[0]][0]
    assert a.value == "2026-11-28(토)" and a.estimated is True
    save_chunk(conn, cid, 1, 1, "요약", ["약속"], [0.0] * 1024)
    c = chunks(conn, cid)[0]
    assert c["summary"] == "요약" and c["tags"] == ["약속"] and (c["seq_start"], c["seq_end"]) == (1, 1)
