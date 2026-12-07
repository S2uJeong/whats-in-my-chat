import json

from app.config import Settings
from app.graph import ask
from app.llm.embedder import FakeEmbedder
from app.llm.fake import FakeLLM
from tests.helpers import seed
from tests.llm.helpers import res

GOOD = json.dumps({"answer": "토요일", "claims": [
    {"text": "토요일에 보기로 함", "citations": [{"seq": 1, "quote": "이번주 토욜"}]}], "not_found": False},
    ensure_ascii=False)
BAD_SEQ = json.dumps({"answer": "x", "claims": [
    {"text": "x", "citations": [{"seq": 999, "quote": "x"}]}], "not_found": False})
SUPPORT_OK = '[{"index": 0, "supported": true, "reason": ""}]'
RECENCY_OK = '{"ok": true, "issues": []}'


def fake(analysis, verify=()):
    return FakeLLM({"input": [res("schedule")], "analysis": [res(a) for a in analysis],
                    "verify": [res(v) for v in verify]})


async def test_pass_first_try(conn):
    cid = seed(conn, [("최수정", "이번주 토욜 ㄱ")])
    r = await ask(conn, cid, "언제?", fake([GOOD], [SUPPORT_OK, RECENCY_OK]), FakeEmbedder(), Settings())
    assert r.retries == 0 and r.verdict.passed and r.answer.answer == "토요일"
    row = conn.execute("select question, retries, tokens from qa_logs where id=?", (r.qa_id,)).fetchone()
    assert row[0] == "언제?" and row[1] == 0 and json.loads(row[2])["input_tokens"] == r.usage.input_tokens > 0


async def test_retry_once_with_feedback(conn):
    cid = seed(conn, [("최수정", "이번주 토욜 ㄱ")])
    llm = fake([BAD_SEQ, GOOD], [SUPPORT_OK, RECENCY_OK])
    r = await ask(conn, cid, "언제?", llm, FakeEmbedder(), Settings())
    assert r.retries == 1 and r.verdict.passed
    analysis_calls = [c for c in llm.calls if c[0] == "analysis"]
    assert "citations_exist" in str(analysis_calls[1][2]) and "#999" in str(analysis_calls[1][2])


async def test_second_failure_marks_unverified(conn):
    cid = seed(conn, [("최수정", "이번주 토욜 ㄱ")])
    r = await ask(conn, cid, "언제?", fake([BAD_SEQ, BAD_SEQ]), FakeEmbedder(), Settings())
    assert not r.verdict.passed and r.retries == 1 and r.answer.claims[0].unverified
    saved = json.loads(conn.execute("select answer_json from qa_logs where id=?", (r.qa_id,)).fetchone()[0])
    assert saved["claims"][0]["unverified"] is True
