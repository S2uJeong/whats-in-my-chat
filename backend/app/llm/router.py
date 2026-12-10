"""Pick a model provider per agent role.

A role's model is written as "<provider>:<model>" in MODEL_INPUT / MODEL_ANALYSIS / MODEL_VERIFY:
  claude-opus-5-5 or anthropic:claude-opus-5-5  -> Anthropic API (ANTHROPIC_API_KEY)
  claude-code:opus                             -> Claude Code CLI signed in with a Claude plan
  ollama:qwen3:4b                              -> local Ollama server
"""
from __future__ import annotations

from typing import Callable

from app.llm.provider import LLM, LLMResult, ModelRole, Usage

PROVIDERS = ("anthropic", "claude-code", "ollama")
ROLES: tuple[ModelRole, ...] = ("input", "analysis", "verify")


def parse_spec(spec: str) -> tuple[str, str]:
    head, sep, rest = spec.partition(":")
    if not sep:
        return "anthropic", spec
    if head not in PROVIDERS:
        raise ValueError(f"unknown model provider {head!r} in {spec!r}; use one of {', '.join(PROVIDERS)}")
    return head, rest


class RouterLLM:
    def __init__(self, routes: dict[str, tuple[str, LLM]]):
        self.routes = routes
        self.usage_by_provider: dict[str, Usage] = {}

    async def complete(self, role, system, messages, tools=None, max_tokens=2048, tool_choice=None) -> LLMResult:
        provider, llm = self.routes[role]
        r = await llm.complete(role, system, messages, tools, max_tokens, tool_choice)
        self.usage_by_provider[provider] = self.usage_by_provider.get(provider, Usage()) + r.usage
        return r


def _default_factories() -> dict[str, Callable]:
    from app.llm.claude_code import ClaudeCodeLLM
    from app.llm.ollama import OllamaLLM
    from app.llm.provider import AnthropicLLM

    return {
        "anthropic": lambda models, s: AnthropicLLM(s, models=models),
        "claude-code": lambda models, s: ClaudeCodeLLM(models, binary=s.claude_code_bin),
        "ollama": lambda models, s: OllamaLLM(models, base_url=s.ollama_url, num_ctx=s.ollama_num_ctx),
    }


def build_llm(settings, factories: dict[str, Callable] | None = None) -> RouterLLM:
    factories = factories or _default_factories()
    specs = {"input": settings.model_input, "analysis": settings.model_analysis, "verify": settings.model_verify}
    by_provider: dict[str, dict[str, str]] = {}
    for role, spec in specs.items():
        provider, model = parse_spec(spec)
        by_provider.setdefault(provider, {})[role] = model
    instances = {p: factories[p](models, settings) for p, models in by_provider.items()}
    return RouterLLM({role: (p, instances[p]) for p, models in by_provider.items() for role in models})
