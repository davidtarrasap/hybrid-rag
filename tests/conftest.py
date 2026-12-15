import os
from collections.abc import Iterator

import psycopg
import pytest


@pytest.fixture(scope="session")
def db_url() -> str:
    url = os.environ.get("HRAG_DB_URL")
    if not url:
        pytest.skip("HRAG_DB_URL not set (run `docker compose up -d db`)")
    return url


@pytest.fixture
def conn(db_url: str) -> Iterator[psycopg.Connection]:
    """A connection to a database with a clean schema."""
    from hybrid_rag.db import apply_schema, connect

    with connect(db_url) as c:
        c.execute("DROP TABLE IF EXISTS chunks, documents CASCADE")
        c.commit()
        apply_schema(c)
        yield c
