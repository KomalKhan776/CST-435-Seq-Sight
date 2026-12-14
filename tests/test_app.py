"""The Streamlit app must render every tab, even when the API is asleep (Render cold start)."""
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "ui" / "app.py"


def test_app_degrades_gracefully_when_api_is_down(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")    # nothing listens here
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("asleep" in w.value for w in at.warning)
    assert len(at.tabs) == 6
    labels = [t.label for t in at.tabs]
    assert labels == ["Concepts", "Try It", "Baseline vs. Attention", "Recent Predictions", "Failure Gallery", "Model Card"]
