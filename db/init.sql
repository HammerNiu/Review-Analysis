-- Runs once, when the Postgres container is first created.
CREATE TABLE IF NOT EXISTS predictions (
    id           BIGSERIAL PRIMARY KEY,
    run_id       VARCHAR(40)  NOT NULL,          -- one consumer run
    source       VARCHAR(20)  NOT NULL,          -- 'sentiment140' or 'trustpilot'
    brand        TEXT,                           -- Trustpilot company domain
    stars        SMALLINT,                       -- Trustpilot star rating (1-5)
    true_label   VARCHAR(10),                    -- human label, or label derived from stars
    vader_label  VARCHAR(10),
    vader_score  DOUBLE PRECISION,
    qwen_label   VARCHAR(10),                    -- NULL if the Qwen server was down
    text         TEXT         NOT NULL,
    created_at   TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS predictions_run_idx    ON predictions (run_id, id);
CREATE INDEX IF NOT EXISTS predictions_source_idx ON predictions (source, brand);
