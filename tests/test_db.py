import psycopg
import pytest

from hybrid_rag.db import apply_schema, as_user

pytestmark = pytest.mark.db


def _seed(conn: psycopg.Connection) -> None:
    conn.execute(
        "INSERT INTO documents (doc_name, company, doc_type, doc_period, sector) VALUES "
        "('BANK_2022_10K', 'Bank', '10k', 2022, 'Financials'), "
        "('POWER_2022_10K', 'Power', '10k', 2022, 'Utilities'), "
        "('PHARMA_2022_10K', 'Pharma', '10k', 2022, 'Health Care')"
    )
    conn.execute(
        "INSERT INTO chunks (doc_name, page, kind, header, text, sector) VALUES "
        "('BANK_2022_10K', 1, 'text', 'Bank', 'net interest income rose', 'Financials'), "
        "('POWER_2022_10K', 2, 'text', 'Power', 'generation capacity grew', 'Utilities'), "
        "('PHARMA_2022_10K', 3, 'text', 'Pharma', 'drug sales grew', 'Health Care')"
    )
    conn.commit()


def test_schema_is_idempotent(conn: psycopg.Connection) -> None:
    apply_schema(conn)
    apply_schema(conn)


def test_user_sees_only_own_sectors(conn: psycopg.Connection) -> None:
    _seed(conn)
    with as_user(conn, "analyst_financials") as cur:
        rows = cur.execute("SELECT sector FROM chunks ORDER BY sector").fetchall()
    assert [r[0] for r in rows] == ["Financials", "Utilities"]


def test_admin_sees_every_sector(conn: psycopg.Connection) -> None:
    _seed(conn)
    with as_user(conn, "admin") as cur:
        assert cur.execute("SELECT count(*) FROM chunks").fetchone() == (3,)


def test_unknown_user_raises(conn: psycopg.Connection) -> None:
    with pytest.raises(KeyError), as_user(conn, "nobody"):
        pass


def test_app_role_without_sectors_sees_nothing(conn: psycopg.Connection) -> None:
    _seed(conn)
    with conn.transaction():
        conn.execute("SET LOCAL ROLE hrag_app")
        assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (0,)


def test_user_sees_only_own_documents(conn: psycopg.Connection) -> None:
    _seed(conn)
    with as_user(conn, "analyst_tech") as cur:
        assert cur.execute("SELECT count(*) FROM documents").fetchone() == (0,)
    with as_user(conn, "analyst_financials") as cur:
        assert cur.execute("SELECT count(*) FROM documents").fetchone() == (2,)
