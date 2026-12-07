from __future__ import annotations

from pathlib import Path

from app.domain import QuestionType
from app.llm.provider import LLM, Usage
from app.prompting.rules import Rule

PROMPTS = Path(__file__).resolve().parent.parent.parent / "prompts"


def build_system(target: str, question_type: QuestionType, rules: list[Rule], core_dir: Path = PROMPTS) -> list[dict]:
    core = (Path(core_dir) / f"{target}_core.md").read_text(encoding="utf-8")
    blocks = [{"type": "text", "text": core, "cache_control": {"type": "ephemeral"}}]
    matched = [r for r in rules if r.matches(target, question_type)]
    if matched:
        blocks.append({"type": "text", "text": "## 추가 규칙\n" + "\n".join(f"- [{r.id}] {r.text}" for r in matched)})
    return blocks


async def classify_question(llm: LLM, question: str, core_dir: Path = PROMPTS) -> tuple[QuestionType, Usage]:
    system = [{"type": "text", "text": (Path(core_dir) / "classify.md").read_text(encoding="utf-8")}]
    r = await llm.complete("input", system, [{"role": "user", "content": question}], None, 20)
    try:
        return QuestionType(r.text.strip()), r.usage
    except ValueError:
        return QuestionType.OTHER, r.usage
