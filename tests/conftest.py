import os
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql


@pytest.fixture(scope="session")
def db_url() -> str:
    """A separate `<db>_test` database, so tests never wipe an ingested corpus."""
    url = os.environ.get("HRAG_DB_URL")
    if not url:
        pytest.skip("HRAG_DB_URL not set (run `docker compose up -d db`)")
    base, _, name = url.rpartition("/")
    test_name = f"{name}_test"
    with psycopg.connect(url, autocommit=True) as admin:
        exists = admin.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (test_name,)
        ).fetchone()
        if not exists:
            admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(test_name)))
    return f"{base}/{test_name}"


@pytest.fixture
def conn(db_url: str) -> Iterator[psycopg.Connection]:
    """A connection to a database with a clean schema."""
    from hybrid_rag.db import apply_schema, connect

    with connect(db_url) as c:
        c.execute("DROP TABLE IF EXISTS chunks, documents CASCADE")
        c.commit()
        apply_schema(c)
        yield c
