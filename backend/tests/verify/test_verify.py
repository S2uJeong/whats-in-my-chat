import pytest

from app.agents.verify.verify_agent import VerifyContext, verify
from app.domain import Annotation, Answer, Citation, Claim, QuestionType
from app.llm.embedder import FakeEmbedder
from app.llm.fake import FakeLLM
from app.store.repo import add_annotations, messages
from app.tools.conversation_tools import ConversationTools
from tests.helpers import seed
from tests.llm.helpers import res, tool_res

SUPPORT_OK = res('[{"index": 0, "supported": true, "reason": ""}]')
SUPPORT_NO = res('[{"index": 0, "supported": false, "reason": "제안일 뿐 확정 아님"}]')
RECENCY_OK = res('{"ok": true, "issues": []}')


def answer_with(seq=1, quote="이번주 토욜", claim="2026-11-28(토)에 만나기로 함"):
    return Answer("토요일", [Claim(claim, [Citation(seq, quote)])], False)


@pytest.fixture
def make_ctx(conn):
    cid = seed(conn, [("최수정", "이번주 토욜 ㄱ"), ("다라", "좋아")])
    mid = messages(conn, cid)[0].id
    add_annotations(conn, [Annotation(mid, "date", "2026-11-28(토)", False, "relative_date", 1)])

    def make(answer, llm=None, qtype=QuestionType.SCHEDULE):
        return VerifyContext(conn, cid, "언제 만나?", qtype, answer, llm or FakeLLM({}),
                             ConversationTools(conn, cid, FakeEmbedder()), [])
    return make


async def test_missing_seq_fails_stage1_only(make_ctx):
    ctx = make_ctx(answer_with(seq=999, quote="x"))
    v, _ = await verify(ctx)
    assert not v.passed and v.stages_run == [1]
    assert v.issues[0].check == "citations_exist" and v.issues[0].claim_index == 0
    assert ctx.llm.calls == []


async def test_quote_mismatch(make_ctx):
    v, _ = await verify(make_ctx(answer_with(quote="이번주 일욜")))
    assert [i.check for i in v.issues] == ["quotes_match"]


async def test_quote_whitespace_normalized(make_ctx):
    llm = FakeLLM({"verify": [SUPPORT_OK, RECENCY_OK]})
    v, _ = await verify(make_ctx(answer_with(quote="이번주   토욜\n"), llm))
    assert v.passed


async def test_date_mismatch(make_ctx):
    v, _ = await verify(make_ctx(answer_with(claim="2026-11-29에 만나기로 함")))
    assert [i.check for i in v.issues] == ["dates_match_annotations"]


async def test_month_day_form_matches(make_ctx):
    llm = FakeLLM({"verify": [SUPPORT_OK, RECENCY_OK]})
    v, _ = await verify(make_ctx(answer_with(claim="11월 28일 토요일에 만나기로 함"), llm))
    assert v.passed


async def test_sent_date_allowed_in_claim(make_ctx):
    llm = FakeLLM({"verify": [SUPPORT_OK, RECENCY_OK]})
    v, _ = await verify(make_ctx(answer_with(claim="11월 23일에 이번주 토요일(11월 28일)로 정함"), llm))
    assert v.passed


async def test_all_stages_pass(make_ctx):
    llm = FakeLLM({"verify": [SUPPORT_OK, RECENCY_OK]})
    v, usage = await verify(make_ctx(answer_with(), llm))
    assert v.passed and v.stages_run == [1, 2, 3] and usage.input_tokens == 20


async def test_support_failure_stops_at_stage2(make_ctx):
    llm = FakeLLM({"verify": [SUPPORT_NO]})
    v, _ = await verify(make_ctx(answer_with(), llm))
    assert not v.passed and v.stages_run == [1, 2]
    assert v.issues[0].check == "support" and "제안" in v.issues[0].reason


async def test_recency_uses_tools_and_reports(make_ctx):
    llm = FakeLLM({"verify": [SUPPORT_OK, tool_res("search", {"query": "토욜"}),
                              res('{"ok": false, "issues": ["#5에서 일요일로 바뀜"]}')]})
    v, _ = await verify(make_ctx(answer_with(), llm))
    assert v.stages_run == [1, 2, 3] and v.issues[0].check == "recency_coverage"
    assert v.issues[0].claim_index is None
    assert llm.calls[1][3] is not None and llm.calls[1][4] is None


async def test_not_found_runs_only_stage3(make_ctx):
    llm = FakeLLM({"verify": [RECENCY_OK]})
    v, _ = await verify(make_ctx(Answer("대화에서 찾지 못했습니다.", [], True), llm))
    assert v.passed and v.stages_run == [3]


async def test_support_accepts_wrapped_array(make_ctx):
    llm = FakeLLM({"verify": [res('{"results": [{"index": 0, "supported": true}]}'), RECENCY_OK]})
    v, _ = await verify(make_ctx(answer_with(), llm))
    assert v.passed


async def test_verify_llm_garbage_becomes_issue_not_exception(make_ctx):
    llm = FakeLLM({"verify": [res("??"), res("??")]})
    v, _ = await verify(make_ctx(answer_with(), llm))
    assert not v.passed and v.issues[0].check == "support" and v.issues[0].claim_index is None


async def test_recency_list_output_is_retried(make_ctx):
    llm = FakeLLM({"verify": [SUPPORT_OK, res('["뭔가"]'), RECENCY_OK]})
    v, _ = await verify(make_ctx(answer_with(), llm))
    assert v.passed
