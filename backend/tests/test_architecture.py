import ast
from pathlib import Path

import yaml

from app.agents.input.enrichers.base import default_enrichers
from app.agents.verify.verify_agent import default_checks
from app.prompting.rules import load_rules

BACKEND = Path(__file__).parent.parent
ROOT = BACKEND.parent
APP = BACKEND / "app"
CASES_DIR = ROOT / "eval" / "cases"


def imported_modules(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_every_component_has_existing_case():
    ids = {yaml.safe_load(p.read_text(encoding="utf-8"))["id"] for p in CASES_DIR.glob("*.yaml")}
    for comp in [*default_enrichers(), *default_checks(), *load_rules(BACKEND / "rules")]:
        assert comp.cases and set(comp.cases) <= ids, comp


def test_agents_do_not_import_each_other():
    for pkg in ["input", "analysis", "verify"]:
        others = {"input", "analysis", "verify"} - {pkg}
        for f in (APP / "agents" / pkg).rglob("*.py"):
            names = imported_modules(f)
            assert not any(n.startswith(f"app.agents.{o}") for o in others for n in names), f


def test_private_dir_is_gitignored():
    text = (ROOT / ".gitignore").read_text()
    assert "eval/private/" in text and "eval/results/" in text
