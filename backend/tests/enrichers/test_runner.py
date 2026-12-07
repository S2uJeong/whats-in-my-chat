from datetime import datetime

from app.agents.input.enrichers.base import run_enrichers
from app.domain import Annotation, Role
from app.store.repo import annotations_for, append_messages, create_conversation, create_upload, messages, upsert_speakers
from tests.conftest import raw


class Spy:
    name = "spy"
    cases = ["x"]

    def __init__(self, version=1):
        self.version = version
        self.seen = []

    def applies(self, msg):
        return True

    def enrich(self, msg):
        self.seen.append(msg.seq)
        return [Annotation(msg.id, "date", f"v{self.version}", False, self.name, self.version)]


def _conv(conn, n):
    cid = create_conversation(conn, "방", "kakao_txt")
    upsert_speakers(conn, cid, {"가나": Role.ME})
    up = create_upload(conn, cid, "a.txt")
    append_messages(conn, cid, up, [raw("가나", f"m{i}") for i in range(n)])
    return cid, up


def _all_anns(conn, cid):
    ids = [m.id for m in messages(conn, cid)]
    return [a for v in annotations_for(conn, ids).values() for a in v]


def test_runner_only_new_messages(conn):
    cid, up = _conv(conn, 2)
    s = Spy()
    assert run_enrichers(conn, cid, [s]) == {"spy": 2}
    append_messages(conn, cid, up, [raw("가나", "m2")])
    s2 = Spy()
    run_enrichers(conn, cid, [s2])
    assert s2.seen == [3] and len(_all_anns(conn, cid)) == 3


def test_runner_reprocesses_on_version_bump(conn):
    cid, _ = _conv(conn, 2)
    run_enrichers(conn, cid, [Spy(1)])
    run_enrichers(conn, cid, [Spy(2)])
    vals = [a.value for a in _all_anns(conn, cid)]
    assert vals == ["v2", "v2"]
