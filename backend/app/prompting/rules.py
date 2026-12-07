from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from app.domain import QuestionType


class RuleError(Exception):
    pass


@dataclass
class Rule:
    id: str
    target: Literal["analysis", "verify"]
    question_types: list[QuestionType]
    text: str
    cases: list[str]

    def matches(self, target: str, qtype: QuestionType) -> bool:
        return self.target == target and (not self.question_types or qtype in self.question_types)


def load_rules(directory: Path) -> list[Rule]:
    rules, seen = [], set()
    for p in sorted(Path(directory).glob("*.yaml")):
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        try:
            r = Rule(str(d["id"]), d["target"], [QuestionType(t) for t in d.get("question_types") or []],
                     str(d["text"]), list(d.get("cases") or []))
        except (KeyError, ValueError) as e:
            raise RuleError(f"{p.name}: {e}") from e
        if r.target not in ("analysis", "verify"):
            raise RuleError(f"{p.name}: bad target {r.target!r}")
        if not r.cases:
            raise RuleError(f"{p.name}: cases must not be empty")
        if r.id in seen:
            raise RuleError(f"{p.name}: duplicate id {r.id!r}")
        seen.add(r.id)
        rules.append(r)
    return rules
