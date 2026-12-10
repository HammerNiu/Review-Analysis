-- Runs once, when the Postgres container is first created.
CREATE TABLE IF NOT EXISTS predictions (
    id           BIGSERIAL PRIMARY KEY,
    run_id       VARCHAR(40)  NOT NULL,          -- one consumer run
    batch_id     BIGINT,                         -- Spark micro-batch
    source       VARCHAR(20)  NOT NULL,          -- e.g. 'sentiment140'
    brand        TEXT,                           -- optional, for review data
    stars        SMALLINT,                       -- optional, for review data
    true_label   VARCHAR(10),                    -- human label
    mllib_label  VARCHAR(10),                    -- MLlib model (the pipeline's prediction)
    vader_label  VARCHAR(10),                    -- VADER baseline, for comparison
    vader_score  DOUBLE PRECISION,
    text         TEXT         NOT NULL,
    created_at   TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS predictions_run_idx    ON predictions (run_id, id);
CREATE INDEX IF NOT EXISTS predictions_source_idx ON predictions (source, brand);

-- Upgrade a table created by an earlier version (VADER + Qwen columns).
-- Safe to run repeatedly; the consumer runs this file on start-up.
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS batch_id    BIGINT;
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS mllib_label VARCHAR(10);
