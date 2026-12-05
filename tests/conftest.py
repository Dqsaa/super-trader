import pytest

from supertrader.strategies import COMMON, STRATEGIES


@pytest.fixture(autouse=True)
def scripted_strategy(monkeypatch):
    """A test-only strategy that buys/sells exactly where the test says (bars['enter_at'] / ['exit_at'])."""
    monkeypatch.setitem(STRATEGIES, "scripted",
                        {"signals": lambda b, p: (b["enter_at"], b["exit_at"]), "genes": dict(COMMON)})
