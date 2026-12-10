import pytest

from app.config import Settings
from app.llm.fake import FakeLLM
from app.llm.provider import Usage
from app.llm.router import RouterLLM, build_llm, parse_spec
from tests.llm.helpers import res


@pytest.mark.parametrize("spec,expected", [
    ("claude-opus-5-5", ("anthropic", "claude-opus-5-5")),
    ("anthropic:claude-sonnet-5-5", ("anthropic", "claude-sonnet-5-5")),
    ("ollama:qwen3:4b", ("ollama", "qwen3:4b")),
    ("claude-code:opus", ("claude-code", "opus")),
])
def test_parse_spec(spec, expected):
    assert parse_spec(spec) == expected


def test_parse_spec_unknown_provider():
    with pytest.raises(ValueError, match="openai"):
        parse_spec("openai:gpt")


async def test_router_dispatches_by_role_and_tracks_usage_per_provider():
    local, claude = FakeLLM({"input": [res("a", Usage(5, 1, 0, 0))]}), FakeLLM({"analysis": [res("b", Usage(7, 2, 0, 0))]})
    r = RouterLLM({"input": ("ollama", local), "analysis": ("claude-code", claude), "verify": ("ollama", local)})
    assert (await r.complete("input", [], [])).text == "a"
    assert (await r.complete("analysis", [], [])).text == "b"
    assert r.usage_by_provider == {"ollama": Usage(5, 1, 0, 0), "claude-code": Usage(7, 2, 0, 0)}


def test_build_llm_shares_one_instance_per_provider_and_skips_unused(monkeypatch):
    made = []

    def factory(name):
        def make(models, settings):
            made.append((name, dict(models)))
            return FakeLLM({})
        return make

    s = Settings(model_input="ollama:qwen3:4b", model_verify="ollama:qwen3:4b", model_analysis="claude-code:opus")
    r = build_llm(s, factories={"anthropic": factory("anthropic"), "ollama": factory("ollama"),
                                "claude-code": factory("claude-code")})
    assert sorted(made) == [("claude-code", {"analysis": "opus"}),
                            ("ollama", {"input": "qwen3:4b", "verify": "qwen3:4b"})]
    assert r.routes["input"][1] is r.routes["verify"][1]


def test_build_llm_default_is_all_anthropic():
    made = []
    s = Settings()
    build_llm(s, factories={"anthropic": lambda m, st: made.append(m) or FakeLLM({})})
    assert made == [{"input": "claude-haiku-5-5", "analysis": "claude-opus-5-5", "verify": "claude-sonnet-5-5"}]
