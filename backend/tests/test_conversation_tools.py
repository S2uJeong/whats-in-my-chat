from datetime import datetime

from app.domain import Annotation, Role
from app.llm.embedder import FakeEmbedder
from app.store.repo import add_annotations, messages
from app.tools.conversation_tools import ConversationTools
from tests.helpers import seed


def test_search_finds_and_formats(conn):
    cid = seed(conn, [("다라", "혹시 양갈비 먹니"), ("마바", "아니")])
    out = ConversationTools(conn, cid, FakeEmbedder()).search("양갈비")
    assert out == ["[#1 2026-11-23 19:00] 다라(친구): 혹시 양갈비 먹니"]


def test_search_short_query_uses_like(conn):
    cid = seed(conn, [("최수정", "요즘 책 읽는 중"), ("다라", "좋다")])
    out = ConversationTools(conn, cid, FakeEmbedder()).search("책")
    assert any("책 읽는" in o for o in out)


def test_search_filters_speaker_and_date(conn):
    cid = seed(conn, [("다라", "양갈비 고고", datetime(2026, 7, 1, 10)),
                      ("마바", "양갈비 좋아", datetime(2026, 7, 2, 10)),
                      ("다라", "양갈비 또", datetime(2026, 8, 1, 10))])
    t = ConversationTools(conn, cid, FakeEmbedder())
    assert len(t.search("양갈비", speaker="다라")) == 2
    assert len(t.search("양갈비", date_from="2026-07-02", date_to="2026-07-31")) == 1


def test_search_scoped_to_conversation(conn):
    a = seed(conn, [("다라", "양갈비 먹자")])
    seed(conn, [("다라", "양갈비 먹자")])
    assert len(ConversationTools(conn, a, FakeEmbedder()).search("양갈비")) == 1


def test_search_includes_annotations(conn):
    cid = seed(conn, [("최수정", "이번주 토욜 ㄱ")])
    mid = messages(conn, cid)[0].id
    add_annotations(conn, [Annotation(mid, "date", "2026-11-28(토)", False, "relative_date", 1)])
    assert "⟨날짜: 2026-11-28(토)⟩" in ConversationTools(conn, cid, FakeEmbedder()).search("토욜")[0]


def test_get_messages_cap(conn):
    cid = seed(conn, [("다라", str(i)) for i in range(250)])
    assert len(ConversationTools(conn, cid, FakeEmbedder()).get_messages(1, 1000)) == 200


def test_list_speakers_and_call(conn):
    cid = seed(conn, [("다라", "hi")])
    t = ConversationTools(conn, cid, FakeEmbedder())
    assert "최수정(나)" in t.list_speakers()
    assert "다라(친구): hi" in t.call("get_messages", {"seq_from": 1, "seq_to": 1})
    assert t.call("search", {"query": "없는말없는말"}) == "(결과 없음)"
    assert {s["name"] for s in t.TOOL_SPECS} == {"search", "get_messages", "list_speakers"}


async def test_search_with_vector_chunks(conn):
    from app.agents.input.input_agent import process_conversation
    from app.config import Settings
    from app.llm.fake import FakeLLM
    from tests.llm.helpers import res

    cid = seed(conn, [("다라", "양갈비 먹자"), ("마바", "좋아")])
    await process_conversation(conn, cid, FakeLLM({"input": [res('{"summary":"s","tags":[]}')]}),
                               FakeEmbedder(), Settings())
    out = ConversationTools(conn, cid, FakeEmbedder()).search("양갈비")
    assert out[0].endswith("양갈비 먹자") and len(out) == 2   # 벡터 경로로 같은 청크의 메시지도 포함


def test_vector_search_not_starved_by_other_rooms(conn):
    from app.store.repo import save_chunk

    e = FakeEmbedder()
    other = seed(conn, [("다라", f"x{i}") for i in range(60)])
    for i in range(60):
        save_chunk(conn, other, i + 1, i + 1, "q", [], e.embed(["양갈비"])[0])   # 다른 방이 상위 50개를 독차지
    mine = seed(conn, [("다라", "전혀 다른 말")])
    save_chunk(conn, mine, 1, 1, "s", [], e.embed(["무관"])[0])
    assert ConversationTools(conn, mine, e).search("양갈비") == ["[#1 2026-11-23 19:00] 다라(친구): 전혀 다른 말"]


def test_call_bad_args_returns_error_text(conn):
    t = ConversationTools(conn, seed(conn, [("다라", "hi")]), FakeEmbedder())
    assert t.call("get_messages", {"seq_from": 1}).startswith("(도구 오류")
    assert t.call("search", {"query": "hi", "limit": "5"})   # 문자열 숫자도 허용
