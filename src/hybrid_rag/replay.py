"""Answer from a saved retrieval run, so the embedder and reranker can use the GPU in one phase
and the answer model in the next. Only ids and scores are saved: the text is read back through
the user's own row-level security."""

from pathlib import Path

import psycopg

from hybrid_rag.db import as_user
from hybrid_rag.eval_retrieval import Result
from hybrid_rag.retrieve import Config, Hit


class Replay:
    def __init__(self, path: Path) -> None:
        self.saved: dict[tuple[str, str, str], Result] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            r = Result.model_validate_json(line)
            self.saved[(r.user, r.config, r.question)] = r

    def hits(
        self, conn: psycopg.Connection, user: str, question: str, config: Config, k: int = 8
    ) -> list[Hit]:
        """The saved top `k`, in order. KeyError if this question was never retrieved."""
        saved = self.saved[(user, config, question)].hits[:k]
        with as_user(conn, user) as cur:
            rows = cur.execute(
                "SELECT id, doc_name, page, sector, kind, header, text FROM chunks"
                " WHERE id = ANY(%s)",
                ([h.chunk_id for h in saved],),
            ).fetchall()
        by_id = {r[0]: r for r in rows}
        return [
            Hit(
                chunk_id=h.chunk_id,
                doc_name=by_id[h.chunk_id][1],
                page=by_id[h.chunk_id][2],
                sector=by_id[h.chunk_id][3],
                kind=by_id[h.chunk_id][4],
                header=by_id[h.chunk_id][5],
                text=by_id[h.chunk_id][6],
                scores=h.scores,
            )
            for h in saved
            if h.chunk_id in by_id
        ]
