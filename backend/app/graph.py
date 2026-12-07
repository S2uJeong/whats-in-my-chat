from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.analysis.analysis_agent import analyze
from app.agents.verify.verify_agent import Verdict, VerifyContext, verify
from app.domain import Answer, QuestionType
from app.llm.provider import Usage
from app.prompting.assemble import PROMPTS, classify_question
from app.prompting.rules import load_rules
from app.store import repo
from app.tools.conversation_tools import ConversationTools

RULES_DIR = PROMPTS.parent / "rules"
MAX_RETRIES = 1


@dataclass
class QAResult:
    qa_id: int
    answer: Answer
    verdict: Verdict
    retries: int
    usage: Usage


class State(TypedDict, total=False):
    question: str
    qtype: Any
    answer: Any
    verdict: Any
    retries: int
    feedback: list[str]
    usage: Any


def _mark_unverified(answer: Answer, verdict: Verdict) -> None:
    for issue in verdict.issues:
        targets = answer.claims if issue.claim_index is None else answer.claims[issue.claim_index:issue.claim_index + 1]
        for c in targets:
            c.unverified = True


async def ask(conn, conversation_id: int, question: str, llm, embedder, settings, rules=None) -> QAResult:
    rules = load_rules(RULES_DIR) if rules is None else rules
    tools = ConversationTools(conn, conversation_id, embedder)

    async def classify_node(s: State) -> State:
        qtype, u = await classify_question(llm, s["question"])
        return {"qtype": qtype, "usage": s["usage"] + u}

    async def analyze_node(s: State) -> State:
        ans, u = await analyze(llm, tools, s["question"], s["qtype"], rules, feedback=s.get("feedback"))
        return {"answer": ans, "usage": s["usage"] + u}

    async def verify_node(s: State) -> State:
        ctx = VerifyContext(conn, conversation_id, s["question"], s["qtype"], s["answer"], llm, tools, rules)
        v, u = await verify(ctx)
        return {"verdict": v, "usage": s["usage"] + u}

    def retry_node(s: State) -> State:
        return {"retries": s["retries"] + 1,
                "feedback": [f"[{i.check}] {i.reason}" for i in s["verdict"].issues]}

    def route(s: State) -> str:
        return "retry" if not s["verdict"].passed and s["retries"] < MAX_RETRIES else "done"

    g = StateGraph(State)
    g.add_node("classify", classify_node)
    g.add_node("analyze", analyze_node)
    g.add_node("verify", verify_node)
    g.add_node("retry", retry_node)
    g.add_edge(START, "classify")
    g.add_edge("classify", "analyze")
    g.add_edge("analyze", "verify")
    g.add_conditional_edges("verify", route, {"retry": "retry", "done": END})
    g.add_edge("retry", "analyze")
    s = await g.compile().ainvoke({"question": question, "retries": 0, "usage": Usage()})

    answer, verdict = s["answer"], s["verdict"]
    if not verdict.passed:
        _mark_unverified(answer, verdict)
    qa_id = repo.save_qa(conn, conversation_id, question, json.dumps(asdict(answer), ensure_ascii=False),
                         json.dumps(asdict(verdict), ensure_ascii=False), s["retries"], asdict(s["usage"]))
    return QAResult(qa_id, answer, verdict, s["retries"], s["usage"])
