-- Idempotent schema. Chunks inherit their document's sector; row-level security hides chunks
-- (and documents) outside the sectors set for the transaction (app.sectors) from the non-owner role hrag_app.
CREATE EXTENSION IF NOT EXISTS pg_search;
CREATE EXTENSION IF NOT EXISTS vector;

DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'hrag_app') THEN
    CREATE ROLE hrag_app NOLOGIN;
  END IF;
END $$;

CREATE TABLE IF NOT EXISTS documents (
  doc_name   text PRIMARY KEY,
  company    text NOT NULL,
  doc_type   text NOT NULL,
  doc_period int  NOT NULL,
  sector     text NOT NULL,
  UNIQUE (doc_name, sector)
);

CREATE TABLE IF NOT EXISTS chunks (
  id        bigserial PRIMARY KEY,
  doc_name  text NOT NULL,
  page      int  NOT NULL,
  kind      text NOT NULL,
  header    text NOT NULL,
  text      text NOT NULL,
  sector    text NOT NULL,
  embedding vector(1024),
  umap_x    real,
  umap_y    real,
  -- A chunk's sector is its document's, kept in step by the database itself.
  FOREIGN KEY (doc_name, sector) REFERENCES documents (doc_name, sector)
    ON UPDATE CASCADE ON DELETE CASCADE
);

-- English analyzer (stemming, no stopwords): questions are full sentences, not keywords.
CREATE INDEX IF NOT EXISTS chunks_bm25 ON chunks USING bm25 (
  id,
  (header::pdb.simple('stemmer=english', 'stopwords_language=english')),
  (text::pdb.simple('stemmer=english', 'stopwords_language=english')),
  sector
);
CREATE INDEX IF NOT EXISTS chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (doc_name);

ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS by_sector ON chunks;
CREATE POLICY by_sector ON chunks FOR SELECT
  USING (sector = ANY (string_to_array(current_setting('app.sectors', true), '|')));

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS by_sector ON documents;
CREATE POLICY by_sector ON documents FOR SELECT
  USING (sector = ANY (string_to_array(current_setting('app.sectors', true), '|')));

GRANT SELECT ON chunks, documents TO hrag_app;
