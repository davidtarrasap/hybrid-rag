"""Database access. Every user-facing query runs through `as_user`, which drops to the non-owner
role `hrag_app` and sets the user's sectors for row-level security."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import resources

import psycopg
from pgvector.psycopg import register_vector

from hybrid_rag.users import USERS

DEFAULT_URL = "postgresql://hrag:hrag@127.0.0.1:5434/hrag"


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or os.environ.get("HRAG_DB_URL", DEFAULT_URL))
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def apply_schema(conn: psycopg.Connection) -> None:
    sql = resources.files("hybrid_rag").joinpath("schema.sql").read_text(encoding="utf-8")
    conn.execute(sql)  # type: ignore[arg-type]  # trusted, packaged file
    conn.commit()


@contextmanager
def as_user(
    conn: psycopg.Connection, user: str, sectors: frozenset[str] | None = None
) -> Iterator[psycopg.Cursor]:
    """A cursor inside a transaction that only sees `user`'s sectors.

    `sectors` overrides the user's coverage (tests only). An empty set sees nothing.
    """
    allowed = USERS[user] if sectors is None else sectors
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL ROLE hrag_app")
        cur.execute("SELECT set_config('app.sectors', %s, true)", ("|".join(sorted(allowed)),))
        yield cur
