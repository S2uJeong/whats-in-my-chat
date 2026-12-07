from datetime import datetime, timedelta

from app.domain import MessageKind, RawMessage, Role
from app.ingest.merge import MergeStatus, merge
from app.ingest.speakers import suggest_roles


def msgs(contents, day=1, start=0, speaker="가나"):
    base = datetime(2026, 7, day, 10, 0)
    return [RawMessage(base + timedelta(minutes=start + i), speaker, c, MessageKind.TEXT)
            for i, c in enumerate(contents)]


def m(sec, text, minute=0):
    return RawMessage(datetime(2026, 7, 1, 10, minute, sec), "가나", text, MessageKind.TEXT)


def contents(ms):
    return [x.content for x in ms]


def test_first_upload():
    r = merge([], msgs(["a"]))
    assert r.status == MergeStatus.FIRST and contents(r.new) == ["a"]


def test_full_reexport_adds_only_tail():
    old = msgs(["a", "b"]) + [m(0, "ㅋㅋ", 2), m(0, "ㅋㅋ", 2)]
    new = msgs(["a", "b"]) + [m(0, "ㅋㅋ", 2), m(0, "ㅋㅋ", 2)] + msgs(["c", "d"], start=3)
    r = merge(old, new)
    assert r.status == MergeStatus.OVERLAP and contents(r.new) == ["c", "d"]


def test_same_minute_duplicate_in_new_part_kept():
    old = msgs(["a", "b", "c"])
    new = msgs(["b", "c"], start=1) + [m(0, "ㅋㅋ", 5), m(0, "ㅋㅋ", 5)]
    assert contents(merge(old, new).new) == ["ㅋㅋ", "ㅋㅋ"]


def test_txt_vs_csv_precision():
    old = [m(0, "a"), m(0, "b"), m(0, "c")]
    new = [m(16, "a"), m(20, "b"), m(37, "c"), m(40, "d")]
    assert contents(merge(old, new).new) == ["d"]


def test_gap_append():
    r = merge(msgs(["a", "b", "c"], day=1), msgs(["x", "y", "z"], day=5))
    assert r.status == MergeStatus.APPENDED_WITH_GAP and len(r.new) == 3


def test_no_new():
    r = merge(msgs(["a", "b", "c", "d"]), msgs(["b", "c"], start=1))
    assert r.status == MergeStatus.NO_NEW and r.new == []


def test_conflict_when_older_and_unrelated():
    r = merge(msgs(["a", "b"], day=5), msgs(["x", "y"], day=1))
    assert r.status == MergeStatus.CONFLICT and r.new == []


def test_suspect_other_room():
    r = merge(msgs(["a"] * 5, speaker="가나"), msgs(["z"] * 5, speaker="하하", day=9))
    assert r.suspect_other_room


def test_same_room_not_suspect():
    assert not merge(msgs(["a", "b"]), msgs(["b", "c"], start=1)).suspect_other_room


def test_suggest_roles():
    assert suggest_roles(["가나", "다라"], {"가나"}, {}) == {"가나": Role.ME, "다라": Role.FRIEND}
    assert suggest_roles(["다라"], set(), {"다라": Role.OTHER}) == {"다라": Role.OTHER}
