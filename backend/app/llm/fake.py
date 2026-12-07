import copy

from app.llm.provider import LLMResult, ModelRole


class FakeLLM:
    def __init__(self, script: dict[str, list[LLMResult]]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple] = []

    async def complete(self, role: ModelRole, system, messages, tools=None, max_tokens=2048,
                       tool_choice=None) -> LLMResult:
        _check_structure(messages, tools)
        self.calls.append((role, copy.deepcopy(system), copy.deepcopy(messages), tools, tool_choice))
        queue = self.script.get(role) or []
        if not queue:
            raise AssertionError(f"FakeLLM: no scripted response left for role {role!r}")
        return queue.pop(0)


def _check_structure(messages, tools) -> None:
    """Mirror the Anthropic Messages API rules the real server enforces."""
    for a, b in zip(messages, messages[1:]):
        assert a["role"] != b["role"], "roles must alternate"
    pending: set[str] = set()
    for m in messages:
        blocks = m["content"] if isinstance(m["content"], list) else []
        for b in blocks:
            if b.get("type") in ("tool_use", "tool_result"):
                assert tools, "messages contain tool blocks but no tools were passed"
            if b.get("type") == "tool_use":
                pending.add(b["id"])
            if b.get("type") == "tool_result":
                assert b["tool_use_id"] in pending, "tool_result without matching tool_use"
                pending.discard(b["tool_use_id"])
