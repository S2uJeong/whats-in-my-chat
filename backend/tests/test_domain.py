from app.config import Settings
from app.domain import ROLE_LABEL, Role


def test_role_label():
    assert ROLE_LABEL[Role.ME] == "나"


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("MODEL_ANALYSIS", raising=False)
    monkeypatch.delenv("MODEL_INPUT", raising=False)
    assert Settings().model_analysis == "claude-opus-5-5"
    assert Settings().model_input == "claude-haiku-5-5"
