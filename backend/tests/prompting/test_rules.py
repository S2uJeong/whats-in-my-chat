from pathlib import Path

import pytest

from app.domain import QuestionType
from app.llm.fake import FakeLLM
from app.prompting.assemble import build_system, classify_question
from app.prompting.rules import Rule, RuleError, load_rules
from tests.llm.helpers import res

ROOT = Path(__file__).parent.parent.parent
CORE = ROOT / "prompts"


def rule(rid, types):
    return Rule(rid, "analysis", list(types), f"rule {rid}", ["c"])


def test_load_repo_rules():
    rules = load_rules(ROOT / "rules")
    assert any(r.id == "latest_state_wins" and QuestionType.SCHEDULE in r.question_types for r in rules)


def test_empty_cases_rejected(tmp_path):
    (tmp_path / "r.yaml").write_text("id: x\ntarget: analysis\ntext: t\ncases: []\n")
    with pytest.raises(RuleError):
        load_rules(tmp_path)


def test_bad_target_and_duplicate_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("id: x\ntarget: nope\ntext: t\ncases: [c]\n")
    with pytest.raises(RuleError):
        load_rules(tmp_path)
    (tmp_path / "a.yaml").write_text("id: x\ntarget: analysis\ntext: t\ncases: [c]\n")
    (tmp_path / "b.yaml").write_text("id: x\ntarget: verify\ntext: t\ncases: [c]\n")
    with pytest.raises(RuleError):
        load_rules(tmp_path)


def test_only_matching_rules_included():
    rules = [rule("a", [QuestionType.SCHEDULE]), rule("b", [QuestionType.FACT_LOOKUP]), rule("all", [])]
    blocks = build_system("analysis", QuestionType.SCHEDULE, rules, CORE)
    assert "rule a" in blocks[1]["text"] and "rule all" in blocks[1]["text"]
    assert "rule b" not in blocks[1]["text"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}


def test_no_matching_rules_single_block():
    assert len(build_system("analysis", QuestionType.OTHER, [rule("a", [QuestionType.SCHEDULE])], CORE)) == 1


def test_verify_rules_not_in_analysis():
    r = Rule("v", "verify", [], "rule v", ["c"])
    assert len(build_system("analysis", QuestionType.OTHER, [r], CORE)) == 1


def test_core_block_identical_across_question_types():
    rules = [rule("a", [QuestionType.SCHEDULE])]
    a = build_system("analysis", QuestionType.SCHEDULE, rules, CORE)[0]["text"]
    b = build_system("analysis", QuestionType.OTHER, rules, CORE)[0]["text"]
    assert a == b


async def test_classify_known_and_unknown():
    assert (await classify_question(FakeLLM({"input": [res(" schedule\n")]}), "q"))[0] == QuestionType.SCHEDULE
    assert (await classify_question(FakeLLM({"input": [res("weird")]}), "q"))[0] == QuestionType.OTHER
