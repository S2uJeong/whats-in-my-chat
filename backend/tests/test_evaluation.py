import json
from pathlib import Path

from app.config import Settings
from app.domain import Answer, Citation, Claim
from app.evaluation import Case, load_cases, prepare_conversation, run_case, score
from app.llm.embedder import FakeEmbedder
from app.llm.fake import FakeLLM
from app.store.repo import annotations_for, messages
from tests.llm.helpers import res

ROOT = Path(__file__).parent.parent.parent
CASES = ROOT / "eval" / "cases"
FIXTURES = ROOT / "eval" / "fixtures"


def ans(text, not_found=False):
    return Answer(text, [Claim(text, [Citation(1, "x")])], not_found)


def test_load_cases():
    cases = load_cases(CASES)
    assert {c.id for c in cases} >= {"demo_relative_saturday", "demo_book_not_found"}


def test_score_any_of_and_not_found():
    c = Case("x", "f", "가나", "q", [["11월 28일", "11-28"], "풋살"], [], False)
    assert score(c, ans("2026-11-28(토) 풋살"))
    assert not score(c, ans("11월 29일 풋살"))
    nf = Case("y", "f", "가나", "q", [], [], True)
    assert score(nf, ans("대화에서 찾지 못했습니다.", True)) and not score(nf, ans("책 좋아함"))
    neg = Case("z", "f", "가나", "q", [], ["오늘"], False)
    assert not score(neg, ans("오늘 점심"))


async def test_fixture_matches_relative_saturday_case(conn):
    cid = prepare_conversation(conn, FIXTURES / "demo_friends.txt", "가나")
    m = next(m for m in messages(conn, cid) if "이번주 토욜" in m.content)
    assert [a.value for a in annotations_for(conn, [m.id])[m.id]] == ["2026-11-28(토)"]


async def test_run_case_with_fakes(conn):
    case = next(c for c in load_cases(CASES) if c.id == "demo_relative_saturday")
    good = json.dumps({"answer": "11월 28일(토)", "claims": [], "not_found": False}, ensure_ascii=False)
    llm = FakeLLM({"input": [res('{"summary":"s","tags":[]}')] * 10 + [res("schedule")],
                   "analysis": [res(good)], "verify": [res('[]'), res('{"ok":true,"issues":[]}')]})
    out = await run_case(case, FIXTURES, llm, FakeEmbedder(), Settings())
    assert out["passed"] is True and out["verified"] is True and out["retries"] == 0


async def test_run_case_reports_tokens_per_provider_and_time():
    from app.llm.router import RouterLLM
    case = next(c for c in load_cases(CASES) if c.id == "demo_relative_saturday")
    good = json.dumps({"answer": "11월 28일(토)", "claims": [], "not_found": False}, ensure_ascii=False)
    local = FakeLLM({"input": [res('{"summary":"s","tags":[]}')] * 10 + [res("schedule")],
                     "verify": [res('[]'), res('{"ok":true,"issues":[]}')]})
    claude = FakeLLM({"analysis": [res(good)]})
    router = RouterLLM({"input": ("ollama", local), "verify": ("ollama", local), "analysis": ("claude-code", claude)})
    out = await run_case(case, FIXTURES, router, FakeEmbedder(), Settings())
    assert out["tokens_by_provider"]["claude-code"] == 15        # 질문 처리 중 Claude 사용량만
    assert out["tokens_by_provider"]["ollama"] == 45             # 분류 1 + 검증 2 (업로드 요약 제외)
    assert out["upload_tokens_by_provider"]["ollama"] > 0
    assert out["seconds"] >= 0


def test_build_embedder():
    from app.llm.embedder import BgeM3Embedder, OllamaEmbedder, build_embedder
    assert isinstance(build_embedder(Settings(embedder="ollama:bge-m3")), OllamaEmbedder)
    assert isinstance(build_embedder(Settings()), BgeM3Embedder)
