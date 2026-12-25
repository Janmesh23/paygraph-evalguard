-- PayGraph database schema (PostgreSQL + pgvector)
-- Stores structured transactions, velocity aggregates, and policy chunks for hybrid retrieval.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id   TEXT PRIMARY KEY,
    transaction_ts   TIMESTAMPTZ NOT NULL,
    consumer_id      TEXT NOT NULL,
    merchant_id      TEXT NOT NULL,
    card_id          TEXT NOT NULL,
    device_id        TEXT,
    ip_hash          TEXT,
    email_domain     TEXT,
    amount_usd       NUMERIC(12, 2) NOT NULL CHECK (amount_usd >= 0),
    is_fraud         SMALLINT,           -- NULL until chargeback maturity window closes
    label_mature_at  TIMESTAMPTZ,
    segment_bucket   TEXT NOT NULL DEFAULT 'standard',
    dispute_text     TEXT
);

CREATE INDEX IF NOT EXISTS idx_txn_ts ON transactions (transaction_ts);
CREATE INDEX IF NOT EXISTS idx_txn_consumer_ts ON transactions (consumer_id, transaction_ts DESC);
CREATE INDEX IF NOT EXISTS idx_txn_merchant_ts ON transactions (merchant_id, transaction_ts DESC);
CREATE INDEX IF NOT EXISTS idx_txn_device_ts ON transactions (device_id, transaction_ts DESC);

CREATE TABLE IF NOT EXISTS policy_documents (
    clause_id    TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    category     TEXT NOT NULL,          -- fraud | seller_risk | chargeback | credit
    content      TEXT NOT NULL,
    tsv          TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || content)) STORED,
    embedding    VECTOR(384)
);

CREATE INDEX IF NOT EXISTS idx_policy_tsv ON policy_documents USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_policy_hnsw ON policy_documents
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
