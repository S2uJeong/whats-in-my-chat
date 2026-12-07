from datetime import datetime, timedelta

from app.agents.input.chunker import split_chunks
from app.agents.input.input_agent import process_conversation
from app.config import Settings
from app.domain import Message, MessageKind, Role
from app.llm.embedder import FakeEmbedder
from app.llm.fake import FakeLLM
from app.store.repo import chunks
from tests.helpers import seed
from tests.llm.helpers import res

SUMMARY = '{"summary":"s","tags":["약속"],"schedule_candidates":[]}'


def msgs_at(times):
    return [Message(i, 1, i + 1, datetime.fromisoformat(f"2026-07-01 {t}"), 1, "가나", Role.ME, MessageKind.TEXT, "x")
            for i, t in enumerate(times)]


def test_chunk_split_by_gap_and_size():
    assert split_chunks(msgs_at(["10:00", "10:05", "12:00"]), 60, 80) == [(1, 2), (3, 3)]
    assert len(split_chunks(msgs_at(["10:00"] * 170), 60, 80)) == 3
    assert split_chunks([], 60, 80) == []


async def test_process_stores_chunks(conn):
    base = datetime(2026, 7, 1, 10, 0)
    cid = seed(conn, [("다라", f"m{i}", base + timedelta(hours=2 * i)) for i in range(3)])
    llm = FakeLLM({"input": [res(SUMMARY)] * 3})
    n = await process_conversation(conn, cid, llm, FakeEmbedder(), Settings())
    assert n == 3 and len(chunks(conn, cid)) == 3
    assert conn.execute("select count(*) from chunk_vec").fetchone()[0] == 3


async def test_process_only_from_seq_keeps_earlier_chunks(conn):
    base = datetime(2026, 7, 1, 10, 0)
    cid = seed(conn, [("다라", f"m{i}", base + timedelta(hours=2 * i)) for i in range(3)])
    await process_conversation(conn, cid, FakeLLM({"input": [res(SUMMARY)] * 3}), FakeEmbedder(), Settings())
    llm = FakeLLM({"input": [res(SUMMARY)]})
    n = await process_conversation(conn, cid, llm, FakeEmbedder(), Settings(), only_from_seq=3)
    assert n == 1 and [(c["seq_start"], c["seq_end"]) for c in chunks(conn, cid)] == [(1, 1), (2, 2), (3, 3)]


async def test_partial_failure_keeps_done_chunks_and_rerun_fills_gap(conn):
    import pytest
    from app.llm.provider import LLMOutputError

    base = datetime(2026, 7, 1, 10, 0)
    cid = seed(conn, [("다라", f"m{i}", base + timedelta(hours=2 * i)) for i in range(3)])
    bad = res("not json")
    with pytest.raises(LLMOutputError):
        await process_conversation(conn, cid, FakeLLM({"input": [res(SUMMARY), bad, bad, res(SUMMARY)]}),
                                   FakeEmbedder(), Settings())
    assert [(c["seq_start"], c["seq_end"]) for c in chunks(conn, cid)] == [(1, 1), (3, 3)]
    n = await process_conversation(conn, cid, FakeLLM({"input": [res(SUMMARY)]}), FakeEmbedder(), Settings())
    assert n == 1 and [(c["seq_start"], c["seq_end"]) for c in chunks(conn, cid)] == [(1, 1), (2, 2), (3, 3)]


async def test_embedding_runs_off_event_loop_thread(conn):
    import threading

    class ThreadSpy(FakeEmbedder):
        threads = set()

        def embed(self, texts):
            self.threads.add(threading.get_ident())
            return super().embed(texts)

    cid = seed(conn, [("다라", "m")])
    spy = ThreadSpy()
    await process_conversation(conn, cid, FakeLLM({"input": [res(SUMMARY)]}), spy, Settings())
    assert spy.threads and threading.get_ident() not in spy.threads
