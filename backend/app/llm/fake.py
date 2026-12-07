import copy

from app.llm.provider import LLMResult, ModelRole


class FakeLLM:
    def __init__(self, script: dict[str, list[LLMResult]]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple] = []

    async def complete(self, role: ModelRole, system, messages, tools=None, max_tokens=2048) -> LLMResult:
        self.calls.append((role, copy.deepcopy(system), copy.deepcopy(messages), tools))
        queue = self.script.get(role) or []
        if not queue:
            raise AssertionError(f"FakeLLM: no scripted response left for role {role!r}")
        return queue.pop(0)
