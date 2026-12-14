"""Postgres connection helper. DATABASE_URL is the Supabase connection string
(Project Settings -> Database -> Connection string -> URI, session pooler, port 5432)."""
from __future__ import annotations

import os
from pathlib import Path

import psycopg

MIGRATIONS = Path(__file__).resolve().parent / "migrations"


def database_url() -> str | None:
    return os.getenv("DATABASE_URL") or None


def connect(url: str | None = None) -> psycopg.Connection:
    url = url or database_url()
    if not url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    # prepare_threshold=None keeps the connection compatible with Supabase's transaction pooler.
    return psycopg.connect(url, autocommit=True, prepare_threshold=None)


def migrate(conn: psycopg.Connection) -> None:
    for sql_file in sorted(MIGRATIONS.glob("*.sql")):
        conn.execute(sql_file.read_text())
