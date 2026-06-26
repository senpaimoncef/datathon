"""Tests des agents : exécution sécurisée et fallback (sans appel LLM réel)."""
import pytest

agents = pytest.importorskip("agents", reason="langchain/langgraph non installés")


class _OKAgent:
    def invoke(self, _):
        class M:
            content = "résultat ok"
        return {"messages": [M()]}


class _KOAgent:
    def invoke(self, _):
        raise RuntimeError("boom")


def test_safe_invoke_success():
    r = agents.safe_invoke_agent("test", _OKAgent(), "prompt")
    assert r["success"] is True
    assert r["output"] == "résultat ok"
    assert r["error"] is None


def test_safe_invoke_failure_does_not_raise():
    r = agents.safe_invoke_agent("test", _KOAgent(), "prompt")
    assert r["success"] is False
    assert r["output"] is None
    assert "boom" in r["error"]


def test_fallback_strategie_non_vide():
    from crisis_config import load_crisis_config
    cfg = load_crisis_config("cnc")
    txt = agents._fallback_strategie("analyse", cfg)
    assert "FALLBACK" in txt.upper()
