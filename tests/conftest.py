import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def client(monkeypatch):
    """API client with the database switched off (in-memory audit log)."""
    from fastapi.testclient import TestClient
    from api import main

    monkeypatch.delenv("DATABASE_URL", raising=False)
    main.STATE.clear()
    with TestClient(main.app) as c:
        yield c
    main.STATE.clear()


@pytest.fixture
def db_client(monkeypatch):
    """API client wired to a real Postgres (Supabase, or the CI service container)."""
    url = os.getenv("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    from fastapi.testclient import TestClient
    from api import main
    from db.conn import connect, migrate

    with connect(url) as conn:
        migrate(conn)
    main.STATE.clear()
    with TestClient(main.app) as c:
        yield c
    main.STATE.clear()
