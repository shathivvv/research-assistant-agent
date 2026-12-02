import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Run every test offline: fast, free and deterministic (no API key needed)."""
    monkeypatch.setenv("RESEARCH_AGENT_OFFLINE", "1")
    monkeypatch.delenv("SIMULATE_WEB_FAILURE", raising=False)
