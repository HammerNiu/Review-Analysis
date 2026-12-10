-- Creates the reviews table. Runs when the Postgres container is first created,
-- and again on every consumer start-up (it is idempotent).
CREATE TABLE IF NOT EXISTS reviews (
    id          BIGSERIAL PRIMARY KEY,
    run_id      VARCHAR(40)  NOT NULL,          -- one consumer run
    batch_id    BIGINT,                         -- Spark micro-batch
    category    TEXT,                           -- e.g. 'Travel & Vacation'
    company     TEXT,                           -- e.g. 'www.tui.co.uk'
    stars       SMALLINT,                       -- 1-5, given by the reviewer
    sentiment   VARCHAR(10)  NOT NULL,          -- MLlib prediction: positive / negative / neutral
    title       TEXT,
    text        TEXT         NOT NULL,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT now()  -- when the pipeline processed it
);

CREATE INDEX IF NOT EXISTS reviews_created_idx  ON reviews (created_at);
CREATE INDEX IF NOT EXISTS reviews_company_idx  ON reviews (company, created_at);
CREATE INDEX IF NOT EXISTS reviews_category_idx ON reviews (category, created_at);
