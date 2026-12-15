# Spike: does ParadeDB's BM25 respect row-level security?

Date: 2026-12-15. Image `paradedb/paradedb:0.27.2-pg17` (pg_search 0.27.2, pgvector 0.8.6).

Setup: a `chunks` table with a `sector` column, a BM25 index and an HNSW index, RLS enabled with
the policy `sector = ANY(string_to_array(current_setting('app.sectors', true), ','))`, and a
non-owner role `hrag_app` holding only `SELECT`.

| Check (as `hrag_app`) | Result |
|---|---|
| (a) BM25 search with no sector filter in the query, `app.sectors = 'A'` | Only sector A rows. The plan shows the policy pushed into the ParadeDB scan as a heap filter, on the optimized `TopKScanExecState` path. |
| (b) Dense (`<=>`) search, same setting | Only sector A rows. |
| (c) No `app.sectors` set | 0 rows. |
| Table owner, no role switch | Sees every sector: owners bypass RLS, so the application must never query as the owner. |

**Decision:** keep the design. Layer 1 is the explicit sector filter in both branches; layer 2 is
RLS under `SET LOCAL ROLE hrag_app`. No `SECURITY DEFINER` fallback is needed.

**Notes for the build:**
- `key_field` is deprecated since 0.26 and is a no-op. The match operator is `|||` and the score
  is `pdb.score(id)`.
- BM25 statistics (document frequencies) are computed over the whole index, including rows the
  user cannot see. Scores therefore carry a faint signal about hidden documents; ranks and rows
  do not leak. Acceptable here, and noted in the README.
- Index `sector` in the BM25 index too, so the filter can be applied inside the index.
